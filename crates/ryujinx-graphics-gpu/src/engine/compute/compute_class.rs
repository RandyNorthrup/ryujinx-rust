// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compute engine class.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.Compute.ComputeClass`.
//!
//! Implements the full Maxwell compute engine:
//! - Register file (`ComputeClassState`) accepting every method write.
//! - Embedded inline-to-memory engine (`LaunchDma` / `LoadInlineData`).
//! - Full compute dispatch (`SendSignalingPcasB` -> [`ComputeClass::dispatch_compute`]):
//!   reads the 256-byte [`ComputeQmd`], binds valid constant buffers, compiles or
//!   retrieves the compute shader via `ShaderCache::get_compute_shader`, binds
//!   compute texture/sampler pools, resolves storage buffer descriptors from CBs
//!   (refetching the shader if storage buffer alignment changes), commits texture,
//!   image, buffer, and SupportBuffer bindings, and dispatches via
//!   `Pipeline::dispatch_compute`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Weak};

use ryujinx_graphics_device::DeviceState;
use ryujinx_graphics_gal::Renderer;
use ryujinx_graphics_gal::traits::Pipeline;
use ryujinx_graphics_shader::enums::{BufferUsageFlags, TextureHandleType, TextureUsageFlags};
use ryujinx_graphics_shader::texture_handle;
use ryujinx_graphics_shader::translation::handle_expr::HandleExpr;
use ryujinx_memory::range::{AddressRange, MultiRange};

use super::compute_class_state::ComputeClassState;
use super::compute_qmd::ComputeQmd;
use crate::constants::{
    DRIVER_RESERVED_UNIFORM_BUFFER, MAX_UNKNOWN_STORAGE_SIZE, TOTAL_CP_STORAGE_BUFFERS,
    TOTAL_CP_UNIFORM_BUFFERS,
};
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::inline_to_memory::inline_to_memory_class::InlineToMemoryClass;
use crate::engine::inline_to_memory::inline_to_memory_class_state::InlineToMemoryClassState;
use crate::engine::mapped_size_cache::MappedSizeCache;
use crate::engine::mme::{FifoWord, Mme2SharedState, macro_hle};
use crate::engine::threed::semaphore_updater;
use crate::engine::threed::state_updater::StateUpdaterDeps;
use crate::engine::types::{SamplerIndex, SbDescriptor};
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::{GpuContext, GuestBarrier};
use crate::image::TextureBindingInfo;
use crate::image::texture_bindings_manager::{CbufHostWindow, ComputeImageTrackMode};
use crate::memory::memory_manager::PTE_UNMAPPED;
use crate::shader::{
    COMPUTE_SB_BULK_CAP, COMPUTE_SB_BULK2_CAP, CachedShaderProgram, CachedShaderStage,
    ComputeSbDescSource, GpuChannelComputeState, GpuChannelPoolState, ShaderCodeAccessor,
};

/// Stages of an Ampere compute dispatch timed by [`DispatchDiag`].
#[derive(Clone, Copy)]
enum DispatchStage {
    /// Writing the inline QMD back to guest memory.
    QmdWrite,
    /// Assigning the QMD's constant buffers.
    ConstantBuffers,
    /// Finding (or compiling) the shader.
    Shader,
    /// Reading storage buffer descriptors and assigning them.
    StorageBuffers,
    /// Committing texture, sampler and image bindings.
    Textures,
    /// DLSS upscaler detection.
    Upscaler,
    /// Synchronizing the BDA page table.
    BdaTable,
    /// Committing buffer bindings.
    Buffers,
    /// Sending the dispatch to the renderer.
    Dispatch,
    /// Releasing the QMD's semaphores.
    Release,
}

/// Number of [`DispatchStage`]s.
const DISPATCH_STAGE_COUNT: usize = 10;

/// Where the time of Ampere compute dispatches goes (`RYUJINX_DIAG_STATS=1`).
#[derive(Default)]
struct DispatchDiag {
    /// Number of dispatches.
    dispatches: u64,
    /// Number of dispatches that use the BDA page table.
    bda_dispatches: u64,
    /// Number of those that may write through it, which all buffers are overlaid for.
    bda_write_dispatches: u64,
    /// Number of those that had to search all buffers for guest writes.
    bda_searches: u64,
    /// Number of read-only BDA dispatches that hit `last_bda_sync_key`.
    bda_key_hits: u64,
    /// Number of `last_bda_sync_key` hits that re-published the cached L1 BDA
    /// after a channel switch without running `sync_bda_page_table`.
    bda_l1_rebinds: u64,
    /// Number of BDA dispatches that missed `last_bda_sync_key` (or wrote raw).
    bda_key_misses: u64,
    /// Breakdown of `bda_key_misses`: `[write, no_prev, remap, backing, evict, delta, div, tex, tbl_ev, hole, frame]`.
    bda_miss_reasons: [u64; 11],
    /// Accumulated pure page-table `sync_bda_page_table` nanoseconds per `bda_miss_reasons` bucket.
    bda_miss_ns: [u64; 11],
    /// Nanoseconds spent in `guest_writes.prepare_bda_sync`.
    bda_prep_ns: u64,
    /// Nanoseconds spent in `support_buffer_updater.sync_bda_page_table` excluding buffer sync.
    bda_pt_ns: u64,
    /// Nanoseconds spent in `buffer_cache.synchronize_bda_buffers` across key hits and misses.
    bda_buf_ns: u64,
    /// Whole-shader CB descriptor snapshot hits in `StorageBuffers`.
    sb_snap_hits: u64,
    /// Snapshot outcomes `[wide_cnt, no_way, wide_slot, fast_rebind, valid, desc]`.
    sb_snap_miss: [u64; 6],
    /// Per-slot `cp_ssbo_slot_cache` hits in `StorageBuffers`.
    sb_slot_hits: u64,
    /// Pool fast-path (`try_lookup_compute_sb_pool_with_frame`) hits in `StorageBuffers`.
    sb_pool_hits: u64,
    /// `cp_contig_spans` hits avoiding `MappedSizeCache` / PTE walks.
    sb_span_hits: u64,
    /// Slow 16-byte NVN SSBO binds falling back to `set_compute_storage_buffer`.
    sb_slow_16b: u64,
    /// Slow raw 8-byte pointer SSBO binds falling back to `set_compute_storage_buffer`.
    sb_slow_raw: u64,
    /// Shader re-fetches caused by `has_unaligned_storage_buffers` flipping.
    sb_refetches: u64,
    /// `last_qmd_pages` misses during `QmdWrite`.
    qmd_page_misses: u64,
    /// `QmdWrite` dispatches whose 4 KiB page overlapped a cached buffer.
    qmd_ov_page: u64,
    /// `QmdWrite` dispatches whose 256-byte QMD actually overlapped a cached buffer.
    qmd_ov_256: u64,
    /// `QMDv3` constant buffer slot cache hits.
    cb_slot_hits: u64,
    /// `QMDv3` constant buffer slot cache misses calling `set_compute_uniform_buffer`.
    cb_slot_sets: u64,
    /// Accumulated time of each [`DispatchStage`] in nanoseconds.
    stage_ns: [u64; DISPATCH_STAGE_COUNT],
    /// End of the previous stage, `None` while diagnostics are off.
    last: Option<std::time::Instant>,
}

impl DispatchDiag {
    /// Restarts the clock ahead of the first stage.
    #[inline]
    fn start(&mut self) {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
            self.last = Some(std::time::Instant::now());
        }
    }

    /// Attributes the time since the previous stage to `stage`.
    #[inline]
    fn end_stage(&mut self, stage: DispatchStage) {
        if let Some(last) = &mut self.last {
            let now = std::time::Instant::now();
            self.stage_ns[stage as usize] +=
                u64::try_from((now - *last).as_nanos()).unwrap_or(u64::MAX);
            *last = now;
        }
    }
}

impl Drop for DispatchDiag {
    #[allow(clippy::cast_precision_loss)]
    fn drop(&mut self) {
        if self.dispatches == 0 || self.last.is_none() {
            return;
        }
        let ms = |stage: DispatchStage| self.stage_ns[stage as usize] as f64 / 1e6;
        eprintln!(
            "[diag-compute] dispatches={} bda={} (writes={} searches={}) total={:.1}ms | qmd={:.1} cb={:.1} shader={:.1} sb={:.1} tex={:.1} upscaler={:.1} bda={:.1} buf={:.1} dispatch={:.1} release={:.1}",
            self.dispatches,
            self.bda_dispatches,
            self.bda_write_dispatches,
            self.bda_searches,
            self.stage_ns.iter().sum::<u64>() as f64 / 1e6,
            ms(DispatchStage::QmdWrite),
            ms(DispatchStage::ConstantBuffers),
            ms(DispatchStage::Shader),
            ms(DispatchStage::StorageBuffers),
            ms(DispatchStage::Textures),
            ms(DispatchStage::Upscaler),
            ms(DispatchStage::BdaTable),
            ms(DispatchStage::Buffers),
            ms(DispatchStage::Dispatch),
            ms(DispatchStage::Release),
        );
        eprintln!(
            "[diag-compute-sb] snap={} miss[wc={} way={} ws={} rebind={} val={} desc={}] slot={} pool={} span={} slow16={} slow_raw={} refetch={} | qmd_miss={} qmd_ov_pg={} qmd_ov_256={} | cb_hit={} cb_set={}",
            self.sb_snap_hits,
            self.sb_snap_miss[0],
            self.sb_snap_miss[1],
            self.sb_snap_miss[2],
            self.sb_snap_miss[3],
            self.sb_snap_miss[4],
            self.sb_snap_miss[5],
            self.sb_slot_hits,
            self.sb_pool_hits,
            self.sb_span_hits,
            self.sb_slow_16b,
            self.sb_slow_raw,
            self.sb_refetches,
            self.qmd_page_misses,
            self.qmd_ov_page,
            self.qmd_ov_256,
            self.cb_slot_hits,
            self.cb_slot_sets,
        );
        if self.bda_dispatches > 0 {
            const MISS_NAMES: [&str; 11] = [
                "write", "no_prev", "remap", "backing", "evict", "delta", "div", "tex", "tbl_ev",
                "hole", "frame",
            ];
            let miss_parts: Vec<String> = self
                .bda_miss_reasons
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c > 0)
                .map(|(i, &c)| {
                    format!(
                        "{}={c}({:.1}ms)",
                        MISS_NAMES[i],
                        self.bda_miss_ns[i] as f64 / 1e6
                    )
                })
                .collect();
            eprintln!(
                "[diag-bda-cs] hits={} rebind={} misses={} prep={:.1}ms pt={:.1}ms buf={:.1}ms | miss[{}]",
                self.bda_key_hits,
                self.bda_l1_rebinds,
                self.bda_key_misses,
                self.bda_prep_ns as f64 / 1e6,
                self.bda_pt_ns as f64 / 1e6,
                self.bda_buf_ns as f64 / 1e6,
                miss_parts.join(" "),
            );
        }
    }
}

/// Side effect of a compute-class register write that the caller must
/// perform (the Rust analogue of the C# class calling back into the 3D
/// engine it holds a reference to).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeClassAction {
    /// Plain state write; nothing further to do.
    None,
    /// `SendSignalingPcasB` was written: the caller must flush pending 3D
    /// work (deferred draws + queued UBO data) before the dispatch point,
    /// mirroring C# `ComputeClass.SendSignalingPcasB`.
    SendSignalingPcasB,
    /// Ampere `NVC7C0_SEND_SIGNALING_PCAS2_B` (`0x02C0`) was written with the
    /// encoded PCAS action (`SCHEDULE`, `INVALIDATE_COPY_SCHEDULE`,
    /// `DECREMENT_DEPENDENCE`, `INCREMENT_DEPENDENCE`).
    SendSignalingPcas2B(u32),
    /// Ampere `NVC7C0_LOAD_INLINE_QMD_DATA(63)` (`0x041C`) completed an inline
    /// 256-byte QMD upload (`0x0320..=0x041C`) and scheduled it.
    DispatchInlineQmd,
    /// Ampere `NVC7C0_REPORT_SEMAPHORE_EXECUTE` (`0x0168`) was written.
    ReportAmpereSemaphore(i32),
    /// Legacy/Compute `NVC7C0_SET_REPORT_SEMAPHORE_D` (`0x1B0C`) was written.
    ReportLegacySemaphore(i32),
}

/// Sentinel entry for [`ComputeClass::cp_ssbo_slot_cache`] that never matches
/// any real compute storage-buffer binding.
const CP_SSBO_SLOT_EMPTY: (u64, u64, u64, BufferUsageFlags) =
    (u64::MAX, u64::MAX, u64::MAX, BufferUsageFlags::empty());

/// Sentinel entry for [`ComputeClass::cp_ubo_slot_cache`] that never matches
/// any real `QMDv3` constant buffer binding.
const CP_UBO_SLOT_EMPTY: (u64, u64, u64) = (u64::MAX, u64::MAX, u64::MAX);

/// Maximum byte span bulk-read from the primary compute SSBO descriptor CB.
const BULK_CB_CAP: usize = COMPUTE_SB_BULK_CAP;

/// Maximum byte span bulk-read from an optional secondary compute SSBO descriptor CB.
const BULK2_CB_CAP: usize = COMPUTE_SB_BULK2_CAP;

/// Reads 16 bytes from a validated host pointer into live guest DRAM via
/// relaxed atomic loads (data-race-free against concurrent guest CPU writes).
///
/// # Safety
///
/// `ptr..ptr.add(16)` must lie inside a committed contiguous span of the
/// unprotected linear DRAM backing view valid for the duration of the call.
#[inline]
unsafe fn read_16_from_compute_host_ptr(ptr: *const u8) -> [u8; 16] {
    let addr = ptr as usize;
    if (addr & 7) == 0 {
        // SAFETY: `ptr` is 8-byte aligned and valid for 16 bytes.
        #[allow(clippy::cast_ptr_alignment)]
        let atoms = unsafe { &*ptr.cast::<[std::sync::atomic::AtomicU64; 2]>() };
        let w0 = atoms[0]
            .load(std::sync::atomic::Ordering::Relaxed)
            .to_ne_bytes();
        let w1 = atoms[1]
            .load(std::sync::atomic::Ordering::Relaxed)
            .to_ne_bytes();
        [
            w0[0], w0[1], w0[2], w0[3], w0[4], w0[5], w0[6], w0[7], w1[0], w1[1], w1[2], w1[3],
            w1[4], w1[5], w1[6], w1[7],
        ]
    } else if (addr & 3) == 0 {
        // SAFETY: `ptr` is 4-byte aligned and valid for 16 bytes.
        #[allow(clippy::cast_ptr_alignment)]
        let atoms = unsafe { &*ptr.cast::<[std::sync::atomic::AtomicU32; 4]>() };
        let w0 = atoms[0]
            .load(std::sync::atomic::Ordering::Relaxed)
            .to_ne_bytes();
        let w1 = atoms[1]
            .load(std::sync::atomic::Ordering::Relaxed)
            .to_ne_bytes();
        let w2 = atoms[2]
            .load(std::sync::atomic::Ordering::Relaxed)
            .to_ne_bytes();
        let w3 = atoms[3]
            .load(std::sync::atomic::Ordering::Relaxed)
            .to_ne_bytes();
        [
            w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3], w2[0], w2[1], w2[2], w2[3],
            w3[0], w3[1], w3[2], w3[3],
        ]
    } else {
        let mut out = [0u8; 16];
        for (i, dst) in out.iter_mut().enumerate() {
            // SAFETY: `ptr.add(i)` is within the validated 16-byte span.
            let atom = unsafe { &*ptr.add(i).cast::<std::sync::atomic::AtomicU8>() };
            *dst = atom.load(std::sync::atomic::Ordering::Relaxed);
        }
        out
    }
}

/// Backing source for a bulk-resolved compute SSBO descriptor CB span.
#[derive(Clone, Copy)]
enum SbBulkSource {
    /// Not resolved.
    None,
    /// Direct validated contiguous host address inside the linear DRAM
    /// backing view (`len` bytes valid from `host_addr`).
    Direct { host_addr: usize, len: usize },
    /// Copied into `scratch_sb_bulk` / `scratch_sb_bulk2` via `physical().read`.
    Scratch,
}

/// Materializes one 16-byte storage-buffer descriptor from its bulk backing
/// view or scratch buffer.
#[inline]
fn sb_bulk_desc_bytes(
    source: ComputeSbDescSource,
    bulk_src: SbBulkSource,
    bulk2_src: SbBulkSource,
    bulk: &[u8; BULK_CB_CAP],
    bulk2: &[u8; BULK2_CB_CAP],
    fallback: [u8; 16],
) -> [u8; 16] {
    match source {
        ComputeSbDescSource::Primary(rel) => {
            let off = usize::from(rel);
            match bulk_src {
                SbBulkSource::Direct { host_addr, len } => {
                    debug_assert!(off + 16 <= len);
                    // SAFETY: `host_addr..host_addr + len` was verified contiguous
                    // inside the committed linear DRAM backing view for this dispatch.
                    unsafe { read_16_from_compute_host_ptr((host_addr as *const u8).add(off)) }
                }
                SbBulkSource::Scratch => {
                    let mut out = [0u8; 16];
                    out.copy_from_slice(&bulk[off..off + 16]);
                    out
                }
                SbBulkSource::None => [0u8; 16],
            }
        }
        ComputeSbDescSource::Secondary(rel) => {
            let off = usize::from(rel);
            match bulk2_src {
                SbBulkSource::Direct { host_addr, len } => {
                    debug_assert!(off + 16 <= len);
                    // SAFETY: `host_addr..host_addr + len` was verified contiguous
                    // inside the committed linear DRAM backing view for this dispatch.
                    unsafe { read_16_from_compute_host_ptr((host_addr as *const u8).add(off)) }
                }
                SbBulkSource::Scratch => {
                    let mut out = [0u8; 16];
                    out.copy_from_slice(&bulk2[off..off + 16]);
                    out
                }
                SbBulkSource::None => [0u8; 16],
            }
        }
        ComputeSbDescSource::Direct => fallback,
    }
}

/// Number of direct-mapped 4 KiB page translation slots cached for inline QMD
/// writes and `QMDv3` semaphore releases (power of 2; covers 4 MiB / 16,384 QMDs).
const CACHED_PAGE_SLOTS: usize = 1024;

/// Number of MRU physically contiguous GPU VA spans cached across compute
/// storage-buffer descriptor lookups.
const CONTIG_SPAN_WAYS: usize = 32;

/// Number of 2-way sets in the 64 KiB-granule mapped-VA hash cache (512 entries,
/// one 64-byte cache line per set) for 16-byte NVN SSBOs missing the pool cache.
const CP_MAPPED_HASH_SETS: usize = 256;

/// Forward lookahead (`2 MiB`) probed on a mapped-VA hash miss so advancing
/// compute SSBO ring buffers verify once per 2 MiB instead of per dispatch.
const CP_MAPPED_FORWARD_PROBE: u64 = 2 * 1024 * 1024;

/// Maximum VA range (`4 MiB` = 64 granules) stamped into `cp_mapped_hash` per miss.
const CP_MAPPED_STAMP_MAX_BYTES: u64 = 4 * 1024 * 1024;

/// Number of direct-mapped slots tracking repeated non-contiguous 16-byte SSBOs
/// so they bypass redundant pool scans ahead of `set_compute_storage_buffer`.
const CP_SB_NONCONTIG_SLOTS: usize = 256;

/// Number of 2-way sets in [`ComputeClass::cp_sb_va_cache`] (2048 entries),
/// caching resolved physical spans and `Arc<MultiRange>`s for repeated 16-byte
/// NVN compute SSBOs that miss `sb_snap_table` or `BufferManager::cp_sb_pool`.
const CP_SB_VA_CACHE_SETS: usize = 1024;

/// Number of 2-way sets in the compute SSBO descriptor snapshot cache (`2048` entries).
const SB_SNAP_SETS: usize = 1024;

/// Associativity (ways per set) of `sb_snap_table`.
const SB_SNAP_WAYS: usize = 2;

/// Number of `QMDv3` dispatches of one shader VA before attaching write-tracking
/// handles to enable lazy constant-buffer binding (mirrors `ShaderCodeWatch`).
const CP_KNOWN_SHADER_WATCH_THRESHOLD: u32 = 8;

/// Maximum specialization variants cached per compute shader VA for lazy `QMDv3` CB binding.
const CP_KNOWN_SHADER_MAX_VARIANTS: usize = 8;

/// Base set index for a compute program pointer in `sb_snap_table` (used for
/// partial-diff fallback when the exact `(cs_ptr, quick_desc_hash)` set misses).
#[inline]
const fn sb_snap_set_idx(prog_ptr: usize) -> usize {
    let h = (prog_ptr as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 54) as usize) & (SB_SNAP_SETS - 1)
}

/// Computes a fast non-zero 64-bit hash over `cur_valid_mask` and the active
/// 16-byte SSBO descriptors so ping-pong descriptor variants of one compute
/// shader map to distinct sets in `sb_snap_table` while keeping `SB_SNAP_WAYS = 2`.
#[inline]
fn sb_snap_quick_desc_hash(
    cur_valid_mask: u16,
    desc_count: usize,
    descs: &[[u8; 16]; TOTAL_CP_STORAGE_BUFFERS],
) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (u64::from(cur_valid_mask) << 16) | (desc_count as u64);
    h = h.wrapping_mul(K);
    for (i, b) in descs.iter().take(desc_count).enumerate() {
        if (cur_valid_mask & (1u16 << i)) != 0 {
            let lo = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            let hi = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
            h = (h.rotate_left(7) ^ lo).wrapping_mul(K);
            h = (h.rotate_left(7) ^ hi).wrapping_mul(K);
        }
    }
    if h == 0 { 1 } else { h }
}

/// Set index for an exact `(prog_ptr, desc_hash)` snapshot in `sb_snap_table`.
#[inline]
const fn sb_snap_keyed_set_idx(prog_ptr: usize, desc_hash: u64) -> usize {
    let h = (prog_ptr as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ desc_hash.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (((h ^ (h >> 32)) >> 24) as usize) & (SB_SNAP_SETS - 1)
}

/// Promotes `ways[idx]` to MRU position `0`, preserving relative LRU order of
/// `ways[..idx]` (`idx == SB_SNAP_WAYS - 1` rotates the LRU victim into slot `0`).
#[inline]
fn promote_sb_snap_way<T>(ways: &mut [T; SB_SNAP_WAYS], idx: usize) {
    if idx != 0 {
        ways[..=idx].rotate_right(1);
    }
}

/// One 2-way set of verified mapped GPU VA spans `(va_start, va_end, remap_gen)`.
type MappedHashSet = [(u64, u64, u64); 2];

/// Empty [`MappedHashSet`] entry.
const MAPPED_HASH_SET_EMPTY: MappedHashSet = [(u64::MAX, 0, u64::MAX); 2];

/// Cached physically contiguous GPU VA span `[va_start, va_end)` valid while
/// `MemoryManager::remap_generation() == remap_gen`.
#[derive(Clone, Copy)]
struct ContigSpan {
    va_start: u64,
    va_end: u64,
    /// `true` when `va_end` is an exact unmapped or physical-discontinuity
    /// boundary (walk terminated below the 64 MiB unknown-size cap).
    exact_end: bool,
    remap_gen: u64,
}

impl ContigSpan {
    const EMPTY: Self = Self {
        va_start: u64::MAX,
        va_end: 0,
        exact_end: false,
        remap_gen: u64::MAX,
    };
}

/// Looks up `sb_va` in the 32-way MRU contiguous-span cache, promoting hits to
/// way 0 and returning `(remaining_bytes_to_va_end, exact_end)`.
#[inline]
fn lookup_contig_span(
    spans: &mut [ContigSpan; CONTIG_SPAN_WAYS],
    sb_va: u64,
    remap_gen: u64,
) -> Option<(u64, bool)> {
    if spans[0].remap_gen == remap_gen && (spans[0].va_start..spans[0].va_end).contains(&sb_va) {
        return Some((spans[0].va_end - sb_va, spans[0].exact_end));
    }
    if let Some(rel) = spans[1..]
        .iter()
        .position(|e| e.remap_gen == remap_gen && (e.va_start..e.va_end).contains(&sb_va))
    {
        spans[..=rel + 1].rotate_right(1);
        return Some((spans[0].va_end - sb_va, spans[0].exact_end));
    }
    None
}

/// Records a physically contiguous span `[sb_va & !0xFFF, sb_va + len)` in the
/// MRU cache, coalescing with any overlapping span at the same `remap_gen`.
#[inline]
fn record_contig_span(
    spans: &mut [ContigSpan; CONTIG_SPAN_WAYS],
    sb_va: u64,
    len: u64,
    exact_end: bool,
    remap_gen: u64,
) {
    if len == 0 {
        return;
    }
    let va_start = sb_va & !0xFFF;
    let va_end = sb_va.saturating_add(len);
    if let Some(pos) = spans
        .iter()
        .position(|e| e.remap_gen == remap_gen && va_start < e.va_end && va_end > e.va_start)
    {
        spans[pos].va_start = spans[pos].va_start.min(va_start);
        if va_end > spans[pos].va_end {
            spans[pos].va_end = va_end;
            spans[pos].exact_end = exact_end;
        } else if va_end == spans[pos].va_end {
            spans[pos].exact_end |= exact_end;
        }
        spans[..=pos].rotate_right(1);
        return;
    }
    spans.rotate_right(1);
    spans[0] = ContigSpan {
        va_start,
        va_end,
        exact_end,
        remap_gen,
    };
}

/// Looks up `[sb_va, sb_va + len)` in the 256-set × 2-way 64 KiB-granule
/// mapped-VA hash cache in O(1) (one cache line).
#[inline]
fn lookup_mapped_hash(
    table: &mut [MappedHashSet; CP_MAPPED_HASH_SETS],
    sb_va: u64,
    len: u64,
    remap_gen: u64,
) -> bool {
    let Some(req_end) = sb_va.checked_add(len) else {
        return false;
    };
    let set = &mut table[((sb_va >> 16) as usize) & (CP_MAPPED_HASH_SETS - 1)];
    if set[0].2 == remap_gen && sb_va >= set[0].0 && req_end <= set[0].1 {
        return true;
    }
    if set[1].2 == remap_gen && sb_va >= set[1].0 && req_end <= set[1].1 {
        set.swap(0, 1);
        return true;
    }
    false
}

/// Stamps a verified mapped span `[va_start, va_start + mapped_len)` across its
/// 64 KiB granules (up to [`CP_MAPPED_STAMP_MAX_BYTES`]) in `table`, coalescing
/// adjacent spans at the same `remap_gen`.
#[inline]
fn record_mapped_hash(
    table: &mut [MappedHashSet; CP_MAPPED_HASH_SETS],
    va_start: u64,
    mapped_len: u64,
    remap_gen: u64,
) {
    if mapped_len == 0 {
        return;
    }
    let Some(va_end) = va_start.checked_add(mapped_len) else {
        return;
    };
    let stamp_end = va_start.saturating_add(mapped_len.min(CP_MAPPED_STAMP_MAX_BYTES));
    let first_granule = va_start >> 16;
    let last_granule = stamp_end.saturating_sub(1) >> 16;
    for g in first_granule..=last_granule {
        let set = &mut table[(g as usize) & (CP_MAPPED_HASH_SETS - 1)];
        if set[0].2 == remap_gen && va_start <= set[0].1 && va_end >= set[0].0 {
            set[0].0 = set[0].0.min(va_start);
            set[0].1 = set[0].1.max(va_end);
        } else if set[1].2 == remap_gen && va_start <= set[1].1 && va_end >= set[1].0 {
            set[1].0 = set[1].0.min(va_start);
            set[1].1 = set[1].1.max(va_end);
            set.swap(0, 1);
        } else {
            set[1] = set[0];
            set[0] = (va_start, va_end, remap_gen);
        }
    }
}

/// One direct-mapped slot of [`ComputeClass::cp_sb_noncontig`], tracking
/// repeated non-contiguous 16-byte SSBOs so they skip duplicate pool scans.
#[derive(Clone, Copy)]
struct NonContigSbEntry {
    va: u64,
    size: u64,
    remap_gen: u64,
    buf_gen: u64,
    misses: u8,
}

impl NonContigSbEntry {
    const EMPTY: Self = Self {
        va: 0,
        size: 0,
        remap_gen: u64::MAX,
        buf_gen: u64::MAX,
        misses: 0,
    };
}

/// Direct-mapped slot index for [`ComputeClass::cp_sb_noncontig`].
#[inline]
const fn cp_sb_noncontig_idx(sb_va: u64, raw_sz: u64) -> usize {
    let h = (sb_va ^ raw_sz.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 56) as usize) & (CP_SB_NONCONTIG_SLOTS - 1)
}

/// One cached resolved 16-byte NVN compute SSBO entry in
/// [`ComputeClass::cp_sb_va_cache`].
#[derive(Clone)]
struct CpSbVaEntry {
    sb_va: u64,
    raw_sz: u64,
    remap_gen: u64,
    resolved_pa: u64,
    resolved_aligned_size: u32,
    resolved_cache_gen: u64,
    resolved_pool_cslot: u16,
    resolved_multi: Option<Arc<MultiRange>>,
}

impl CpSbVaEntry {
    const EMPTY: Self = Self {
        sb_va: 0,
        raw_sz: 0,
        remap_gen: u64::MAX,
        resolved_pa: PTE_UNMAPPED,
        resolved_aligned_size: 0,
        resolved_cache_gen: u64::MAX,
        resolved_pool_cslot: u16::MAX,
        resolved_multi: None,
    };
}

/// 2-way set index for [`ComputeClass::cp_sb_va_cache`].
#[inline]
const fn cp_sb_va_cache_set(sb_va: u64, raw_sz: u64) -> usize {
    const { assert!(CP_SB_VA_CACHE_SETS == 1024) };
    let h = (sb_va ^ raw_sz.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize
}

/// Looks up a repeated 16-byte NVN compute SSBO `(sb_va, raw_sz)` at
/// `(remap_gen, cur_buf_gen)` in `cache`, promoting way-1 hits to way 0.
#[inline]
fn lookup_cp_sb_va_cache(
    cache: &mut [[CpSbVaEntry; 2]; CP_SB_VA_CACHE_SETS],
    sb_va: u64,
    raw_sz: u64,
    expected_aligned_sz: u32,
    remap_gen: u64,
    cur_buf_gen: u64,
) -> Option<&CpSbVaEntry> {
    let set = &mut cache[cp_sb_va_cache_set(sb_va, raw_sz)];
    let matches = |e: &CpSbVaEntry| {
        e.sb_va == sb_va
            && e.raw_sz == raw_sz
            && e.remap_gen == remap_gen
            && e.resolved_cache_gen == cur_buf_gen
            && ((e.resolved_pa != PTE_UNMAPPED
                && expected_aligned_sz != 0
                && e.resolved_aligned_size == expected_aligned_sz)
                || e.resolved_multi.is_some())
    };
    if matches(&set[0]) {
        return Some(&set[0]);
    }
    if matches(&set[1]) {
        set.swap(0, 1);
        return Some(&set[0]);
    }
    None
}

/// Records a resolved 16-byte NVN compute SSBO `(sb_va, raw_sz)` into way 0
/// of `cache` (demoting the prior way 0 into way 1).
#[inline]
#[allow(clippy::too_many_arguments)]
fn insert_cp_sb_va_cache(
    cache: &mut [[CpSbVaEntry; 2]; CP_SB_VA_CACHE_SETS],
    sb_va: u64,
    raw_sz: u64,
    remap_gen: u64,
    resolved_pa: u64,
    resolved_aligned_size: u32,
    resolved_cache_gen: u64,
    resolved_pool_cslot: u16,
    resolved_multi: Option<Arc<MultiRange>>,
) {
    if sb_va == 0 || raw_sz == 0 || (resolved_pa == PTE_UNMAPPED && resolved_multi.is_none()) {
        return;
    }
    let set = &mut cache[cp_sb_va_cache_set(sb_va, raw_sz)];
    let entry = CpSbVaEntry {
        sb_va,
        raw_sz,
        remap_gen,
        resolved_pa,
        resolved_aligned_size,
        resolved_cache_gen,
        resolved_pool_cslot,
        resolved_multi,
    };
    if set[0].sb_va == sb_va && set[0].raw_sz == raw_sz {
        set[0] = entry;
    } else {
        let prev = std::mem::replace(&mut set[0], entry);
        set[1] = prev;
    }
}

/// Generation-validated 4 KiB page translation and buffer-cache overlap cache
/// used for consecutive inline QMD writes and `QMDv3` semaphore releases.
#[derive(Clone, Copy)]
struct CachedPageOverlap {
    page_va: u64,
    page_pa: u64,
    remap_gen: u64,
    /// `BufferCache::removal_generation()` validating positive page overlaps
    /// (`overlaps_buf == true` and `[ov_buf_start, ov_buf_end)`). Disjoint buffer
    /// insertions leave `removal_gen` unchanged, keeping positive hits warm.
    removal_gen: u64,
    /// `BufferCache::structure_generation()` validating negative overlap bits
    /// (`!overlaps_buf` and negative entries in `checked_256_mask`).
    struct_gen: u64,
    /// `TextureCache::generation_for_64m_bucket(page_pa)` validating `overlaps_tex`
    /// for this 4 KiB physical page (`u64::MAX` while unchecked).
    tex_struct_gen: u64,
    overlaps_buf: bool,
    /// Cached `TextureCache::has_overlap_range(page_pa, 0x1000)` at `tex_struct_gen`.
    overlaps_tex: bool,
    /// `[start, end)` physical bounds of a cached buffer overlapping this page
    /// (allowing O(1) containment checks for 256-byte QMD writes without
    /// querying `BufferCache` again).
    ov_buf_start: u64,
    ov_buf_end: u64,
    /// Per-256B-slot bitmask of QMD sub-page offsets (`0..16`) whose overlap with
    /// `BufferCache` has been checked for this `(page_va, remap_gen)`.
    checked_256_mask: u16,
    /// Cached overlap result for bits set in `checked_256_mask`.
    overlap_256_mask: u16,
    /// Cached `(pool_va, pool_max_id)` key across compute/graphics TIC and TSC
    /// descriptor pools validating `page_in_pool`.
    pool_key: [(u64, i32); 4],
    /// Whether `[page_va, page_va + 0x1010)` overlaps any descriptor pool in `pool_key`.
    page_in_pool: bool,
}

impl CachedPageOverlap {
    const EMPTY: Self = Self {
        page_va: u64::MAX,
        page_pa: PTE_UNMAPPED,
        remap_gen: u64::MAX,
        removal_gen: u64::MAX,
        struct_gen: u64::MAX,
        tex_struct_gen: u64::MAX,
        overlaps_buf: true,
        overlaps_tex: true,
        ov_buf_start: 0,
        ov_buf_end: 0,
        checked_256_mask: 0,
        overlap_256_mask: 0,
        pool_key: [(u64::MAX, -1); 4],
        page_in_pool: true,
    };
}

/// Looks up `page_va` in a direct-mapped [`CachedPageOverlap`] cache, translating
/// and checking physical buffer overlap only on miss. Returns `(entry, was_miss)`.
#[inline]
fn lookup_or_cache_page<'a>(
    cache: &'a mut [CachedPageOverlap; CACHED_PAGE_SLOTS],
    page_va: u64,
    remap_gen: u64,
    removal_gen: u64,
    struct_gen: u64,
    memory_manager: &crate::memory::MemoryManager,
    buffer_cache: &crate::memory::BufferCache,
) -> (&'a mut CachedPageOverlap, bool) {
    let slot = ((page_va >> 12) & (CACHED_PAGE_SLOTS as u64 - 1)) as usize;
    let entry = &mut cache[slot];
    if entry.page_va == page_va && entry.remap_gen == remap_gen {
        if entry.overlaps_buf && entry.removal_gen == removal_gen {
            if entry.struct_gen != struct_gen {
                // Keep positive 256B bits (still valid while `removal_gen` matches)
                // and clear negative 256B bits so newly inserted disjoint buffers re-check.
                entry.checked_256_mask &= entry.overlap_256_mask;
                entry.struct_gen = struct_gen;
            }
            return (entry, false);
        }
        if !entry.overlaps_buf && entry.struct_gen == struct_gen {
            return (entry, false);
        }
        // `page_pa` is still valid because `remap_gen` is unchanged; only refresh
        // the `BufferCache` overlap bounds.
        let page_pa = entry.page_pa;
        let (overlaps_buf, ov_buf_start, ov_buf_end) = if page_pa == PTE_UNMAPPED {
            (false, 0, 0)
        } else {
            buffer_cache
                .lookup_physical_buffer_bounds(page_pa, 0x1000)
                .map_or((false, 0, 0), |(start, end)| (true, start, end))
        };
        entry.removal_gen = removal_gen;
        entry.struct_gen = struct_gen;
        entry.overlaps_buf = overlaps_buf;
        entry.ov_buf_start = ov_buf_start;
        entry.ov_buf_end = ov_buf_end;
        entry.checked_256_mask = 0;
        entry.overlap_256_mask = 0;
        return (entry, true);
    }
    let page_pa = memory_manager.translate(page_va);
    let (overlaps_buf, ov_buf_start, ov_buf_end) = if page_pa == PTE_UNMAPPED {
        (false, 0, 0)
    } else {
        buffer_cache
            .lookup_physical_buffer_bounds(page_pa, 0x1000)
            .map_or((false, 0, 0), |(start, end)| (true, start, end))
    };
    *entry = CachedPageOverlap {
        page_va,
        page_pa,
        remap_gen,
        removal_gen,
        struct_gen,
        tex_struct_gen: u64::MAX,
        overlaps_buf,
        overlaps_tex: true,
        ov_buf_start,
        ov_buf_end,
        checked_256_mask: 0,
        overlap_256_mask: 0,
        pool_key: [(u64::MAX, -1); 4],
        page_in_pool: true,
    };
    (entry, true)
}

/// 4-way MRU cache of the physical [`crate::memory::Buffer`] covering an inline
/// QMD writeback address, avoiding global `MemoryTracking` lock acquisitions on
/// repeat QMD ring dispatches while retaining only a [`Weak`] reference so idle
/// buffer eviction stays unaffected.
struct CachedQmdBuf {
    cache_id: u64,
    removal_gen: u64,
    start: u64,
    end: u64,
    buf: Weak<crate::memory::Buffer>,
}

impl CachedQmdBuf {
    const fn empty() -> Self {
        Self {
            cache_id: u64::MAX,
            removal_gen: u64::MAX,
            start: 0,
            end: 0,
            buf: Weak::new(),
        }
    }
}

/// Resolves the live [`crate::memory::Buffer`] containing `[qmd_pa, qmd_end)`
/// from a 4-way MRU weak cache, falling back to `BufferCache::find_buffer_arc`
/// on miss.
#[inline]
fn lookup_qmd_buf(
    cache: &mut [CachedQmdBuf; 4],
    buffer_cache: &crate::memory::BufferCache,
    removal_gen: u64,
    qmd_pa: u64,
    qmd_end: u64,
) -> Option<Arc<crate::memory::Buffer>> {
    let cache_id = buffer_cache.id();
    let hit = cache.iter().enumerate().find_map(|(i, e)| {
        if e.cache_id == cache_id
            && e.removal_gen == removal_gen
            && qmd_pa >= e.start
            && qmd_end <= e.end
        {
            e.buf.upgrade().map(|buf| (i, buf))
        } else {
            None
        }
    });
    if let Some((i, buf)) = hit {
        if i > 0 {
            cache[..=i].rotate_right(1);
        }
        return Some(buf);
    }
    let buf = buffer_cache.find_buffer_arc(qmd_pa, qmd_end - qmd_pa)?;
    if qmd_pa >= buf.address() && qmd_end <= buf.end_address() {
        cache.rotate_right(1);
        cache[0] = CachedQmdBuf {
            cache_id,
            removal_gen,
            start: buf.address(),
            end: buf.end_address(),
            buf: Arc::downgrade(&buf),
        };
    }
    Some(buf)
}

/// Generation stamp validating one [`SbSnapWay`]. Intentionally excludes CB
/// physical addresses, intervening non-SSBO constant bytes, host-only
/// `rebind_gen`, and `BufferCache::removal_generation` (slot rebinds always
/// validate live handles via `cp_ssbo_slot_cache` / `BufferManager`).
#[derive(Clone, Copy, PartialEq, Eq)]
struct SbSnapStamp {
    remap_gen: u64,
    desc_count: usize,
}

impl SbSnapStamp {
    const EMPTY: Self = Self {
        remap_gen: u64::MAX,
        desc_count: usize::MAX,
    };
}

/// Decoded SSBO address, resolved byte size, and cached physical span inside
/// [`SbSnapWay`], valid while `MemoryManager::remap_generation` matches
/// (`resolved_*` fields are independently guarded by `resolved_cache_gen ==
/// ComputeClass::cp_ssbo_cache_buf_gen`).
#[derive(Clone)]
struct SbSnapSlot {
    sb_va: u64,
    chosen_size: u32,
    explicit_raw_sz: u32,
    resolved_pa: u64,
    resolved_aligned_size: u32,
    resolved_cache_gen: u64,
    resolved_pool_cslot: u16,
    resolved_multi: Option<Arc<MultiRange>>,
}

impl SbSnapSlot {
    const EMPTY: Self = Self {
        sb_va: 0,
        chosen_size: 0,
        explicit_raw_sz: 0,
        resolved_pa: PTE_UNMAPPED,
        resolved_aligned_size: 0,
        resolved_cache_gen: u64::MAX,
        resolved_pool_cslot: u16::MAX,
        resolved_multi: None,
    };
}

/// One way of the 128-set × 2-way compute SSBO descriptor snapshot cache.
#[derive(Clone)]
struct SbSnapWay {
    program: Option<Weak<CachedShaderProgram>>,
    stamp: SbSnapStamp,
    /// Non-zero hash of `(valid_mask, descs[..desc_count])` for exact
    /// `(cs_ptr, quick_desc_hash)` set lookup.
    desc_hash: u64,
    /// Bitmask of descriptor indices (`0..desc_count`) whose 16-byte CB read succeeded.
    valid_mask: u16,
    /// `true` if `info.s_buffers` binds the same `sb.slot` more than once.
    has_dup_slot: bool,
    /// `true` if any `sb.slot >= TOTAL_CP_STORAGE_BUFFERS`.
    has_wide_slot: bool,
    /// Exact 16-byte raw SSBO descriptors from the last dispatch of `program`.
    descs: [[u8; 16]; TOTAL_CP_STORAGE_BUFFERS],
    /// Decoded `(sb_va, chosen_size, explicit_raw_sz)` corresponding to `descs`.
    slots: [SbSnapSlot; TOTAL_CP_STORAGE_BUFFERS],
}

impl SbSnapWay {
    const fn empty() -> Self {
        Self {
            program: None,
            stamp: SbSnapStamp::EMPTY,
            desc_hash: 0,
            valid_mask: 0,
            has_dup_slot: false,
            has_wide_slot: false,
            descs: [[0u8; 16]; TOTAL_CP_STORAGE_BUFFERS],
            slots: [const { SbSnapSlot::EMPTY }; TOTAL_CP_STORAGE_BUFFERS],
        }
    }
}

/// Cached per-variant constant-buffer dependency masks for a previously seen
/// Ampere `QMDv3` compute shader, allowing repeat dispatches to bind only the
/// `QMDv3` CB slots the shader actually reads.
struct CpKnownVariant {
    program: Weak<CachedShaderProgram>,
    /// Texture buffer index for which `(tex_cb_mask, img_cb_mask, used_cb_mask)`
    /// were computed.
    tbi: i32,
    /// Compute CB slot mask read by texture/sampler handles (`u32::MAX` = unknown).
    tex_cb_mask: u32,
    /// Compute CB slot mask read by storage-image handles (`u32::MAX` = unknown).
    img_cb_mask: u32,
    /// Union of `QMDv3` CB slots (`0..8`) read by UBO bindings, SSBO descriptors,
    /// and texture/image handles (`0xFF` when unknown).
    used_cb_mask: u8,
}

/// Per-`shader_gpu_va` cache of previously compiled Ampere `QMDv3` compute
/// variants paired with write-tracking handles guarding the guest shader code.
struct CpKnownShader {
    mm_id: u64,
    remap_gen: u64,
    code_size: u64,
    untracked_writes: u64,
    code_handles: Vec<ryujinx_memory::tracking::RegionHandle>,
    lookups: u32,
    variants: Vec<CpKnownVariant>,
}

/// Snapshot of every generation observed by
/// `SupportBufferUpdater::sync_bda_page_table` for a BDA compute dispatch.
/// Unrelated graphics `global_fdg` / `gpu_write_epoch` and per-frame ticks are
/// excluded (`frame_bucket = frame >> 6` = 64 frames stays well inside
/// `TEX_EVICT_MIN_FRAMES = 120` and `SLAB_PRUNE_MAX_FRAMES = 240` while
/// matching `PROMOTE_PRUNE_COOLDOWN_FRAMES = 60`) so consecutive BDA dispatches
/// on the same channel skip redundant table syncs.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BdaSyncKey {
    cache_id: u64,
    remap_gen: u64,
    backing_gen: u64,
    eviction_gen: u64,
    delta_cursor: u64,
    tex_gen_bucket: u64,
    frame_bucket: u64,
    divergence_gen: u64,
    bda_evict_gen: u64,
    hole_slab_dirty_gen: u64,
}

impl BdaSyncKey {
    #[inline]
    fn capture<R: Renderer + 'static>(deps: &StateUpdaterDeps<'_, R>) -> Self {
        Self {
            cache_id: deps.buffer_cache.id(),
            remap_gen: deps.memory_manager.bda_remap_generation(),
            backing_gen: deps.buffer_cache.backing_generation(),
            eviction_gen: deps.buffer_cache.eviction_generation(),
            delta_cursor: deps.buffer_cache.physical_delta_cursor(),
            // Matches `TEX_EVICT_GEN_INTERVAL = 64` so single block-linear
            // texture changes do not trigger full page-table sync checks.
            tex_gen_bucket: deps.texture_cache.large_block_linear_generation() >> 6,
            frame_bucket: deps.context.frame_number() >> 6,
            divergence_gen: crate::memory::buffer::global_gpu_divergence_gen(),
            bda_evict_gen: deps.support_buffer_updater.bda_evict_generation(),
            hole_slab_dirty_gen: crate::memory::bda_page_table::linux_hole_slab_dirty_gen(),
        }
    }

    /// Returns `true` if `self` and `other` match on every generation that can
    /// affect this channel's BDA page table. Keyed on `delta_cursor` +
    /// `backing_gen` + `eviction_gen` rather than raw `BufferCache::generation`
    /// so non-structural buffer ticks that produce no physical delta do not
    /// trigger redundant page-table syncs. When `all_buffers_overlaid` is
    /// `true` (every buffer was already overlaid by a `writes_raw` sync and no
    /// read-only sync left newly unoverlaid buffers since), an unrelated
    /// `divergence_gen` bump cannot queue any pending overlay for this table.
    #[inline]
    const fn matches(self, other: Self, all_buffers_overlaid: bool) -> bool {
        self.cache_id == other.cache_id
            && self.remap_gen == other.remap_gen
            && self.backing_gen == other.backing_gen
            && self.eviction_gen == other.eviction_gen
            && self.delta_cursor == other.delta_cursor
            && self.tex_gen_bucket == other.tex_gen_bucket
            && self.frame_bucket == other.frame_bucket
            && self.bda_evict_gen == other.bda_evict_gen
            && self.hole_slab_dirty_gen == other.hole_slab_dirty_gen
            && (all_buffers_overlaid || self.divergence_gen == other.divergence_gen)
    }
}

/// Strictly gates whether a compute dispatch can have produced host-visible
/// readback data that requires a semaphore-release readback host sync.
#[inline]
const fn should_mark_pending_readback_dispatch(
    wrote_readback_ssbo: bool,
    uses_global_bda_write: bool,
    wrote_linear_readback_image: bool,
) -> bool {
    wrote_readback_ssbo || uses_global_bda_write || wrote_linear_readback_image
}

/// Number of direct-mapped entries in [`ComputeClass::cp_shared_bindings`].
const CP_SHARED_BINDINGS_CACHE_LEN: usize = 32;

/// Cached `Arc`-backed compute shader texture/image binding slices keyed by
/// `Weak<CachedShaderProgram>` so shader switches call `set_compute_bindings_arc`
/// with zero slice copies or heap allocations.
struct CachedCpShaderBindings {
    program: Weak<CachedShaderProgram>,
    textures: Arc<[TextureBindingInfo]>,
    images: Arc<[TextureBindingInfo]>,
}

/// Compute engine class.
///
/// Owns the compute register file and an embedded inline-to-memory engine
/// (mirrors C# `_i2mClass = new InlineToMemoryClass(context, channel,
/// initializeState: false)` -- the I2M registers alias the head of the
/// compute register file).
pub struct ComputeClass<R: Renderer> {
    /// Backing register state.
    state: DeviceState<ComputeClassState>,
    /// Shared GPU context (C# `_context`).
    context: Arc<GpuContext<R>>,
    /// The embedded Inline-to-Memory engine, sharing this engine's register
    /// file: `LaunchDma`/`LoadInlineData` reinterpret the compute state as
    /// [`InlineToMemoryClassState`] (mirrors C# `Unsafe.As`).
    i2m: InlineToMemoryClass<R>,
    /// Ampere `QMDv3` pending dependence counters (`qmd_va -> remaining_deps`).
    pending_qmds: HashMap<u64, u32>,
    /// Unbroken sequence of `HMMA` tensor-SSBO compute shader VAs currently
    /// executing prior to a final `HMMA` color-image output pass.
    pending_hmma_tensor_chain: Vec<u64>,
    /// `HMMA` tensor-SSBO compute shader VAs verified to feed directly into an
    /// accelerated `HMMA` DLSS/DLAA color-image output pass.
    confirmed_hmma_tensor_shaders: HashSet<u64>,
    /// Input 2D color texture bound by the first pass of the active `HMMA` chain.
    pending_hmma_chain_src_color: Option<Arc<crate::image::texture::Texture<R>>>,
    /// Input 2D color texture bound by the immediately preceding non-`HMMA`
    /// compute dispatch (e.g. NVIDIA DLSS preprocess before `UNet` layers).
    last_non_hmma_color_input: Option<Arc<crate::image::texture::Texture<R>>>,
    /// Sticky flag set once any `HMMA` compute shader has been dispatched on this
    /// channel so non-`HMMA` titles skip per-dispatch `best_compute_color_input`
    /// scans completely.
    has_seen_hmma_shader: bool,
    /// Memoized mapped sizes behind storage buffer addresses.
    mapped_sizes: MappedSizeCache,
    /// Constant buffer slots that the last dispatch assigned.
    cp_ubo_bound_mask: u32,
    /// Per-slot last programmed `(gpu_va, size, remap_gen)` for Ampere `QMDv3`
    /// constant buffers (`0..8`), skipping `set_compute_uniform_buffer` on
    /// unchanged slots while `cp_ubo_slot_buf_gen[i] == BufferCache::removal_generation()`
    /// or after live-buffer revalidation via `cp_ubo_slot_live[i]`.
    cp_ubo_slot_cache: [(u64, u64, u64); 8],
    /// Per-slot `BufferCache::removal_generation()` paired with `cp_ubo_slot_cache`
    /// so unrelated `BufferCache` removals revalidate live slots lazily instead
    /// of wiping all 8 slots.
    cp_ubo_slot_buf_gen: [u64; 8],
    /// Weak handle + `(pa, size)` of the physical [`crate::memory::Buffer`]
    /// backing each single-range `QMDv3` constant-buffer slot (`0..8`) for O(1)
    /// live revalidation across unrelated `BufferCache::removal_generation` bumps.
    cp_ubo_slot_live: [Option<(u64, u64, Weak<crate::memory::Buffer>)>; 8],
    /// Previously compiled Ampere `QMDv3` compute shaders keyed by `shader_gpu_va`,
    /// enabling lazy CB binding for verified code-unchanged cache hits.
    cp_known_shaders: HashMap<u64, CpKnownShader>,
    /// `MemoryManager::id()` for which `cached_backing_host` was queried.
    cached_backing_mm_id: u64,
    /// `PhysicalMemory::cpu_remap_generation()` paired with `cached_backing_host`.
    cached_backing_cpu_remap_gen: u64,
    /// Cached linear DRAM backing `(base_ptr, size)` for fast raw SSBO descriptor
    /// and constant-buffer reads.
    cached_backing_host: Option<(usize, usize)>,
    /// Per-slot last programmed `(sb_va, explicit_raw_sz, remap_gen, flags)`
    /// for Ampere compute storage buffers, skipping `mapped_sizes` queries and
    /// `set_compute_storage_buffer` on unchanged slots.
    cp_ssbo_slot_cache: [(u64, u64, u64, BufferUsageFlags); TOTAL_CP_STORAGE_BUFFERS],
    /// Exact resolved byte size paired with each slot in `cp_ssbo_slot_cache`.
    cp_ssbo_slot_size: [u64; TOTAL_CP_STORAGE_BUFFERS],
    /// `BufferCache::removal_generation()` corresponding to `cp_ssbo_slot_cache`.
    cp_ssbo_cache_buf_gen: u64,
    /// 1024-set × 2-way (`2048`-entry) compute SSBO descriptor & decoded-slot
    /// snapshot cache, enabling O(2) whole-shader hits, zero-decode fast slot
    /// rebinds across multi-pass compute chains, and in-place updates on partial diffs.
    sb_snap_table: Box<[[SbSnapWay; SB_SNAP_WAYS]; SB_SNAP_SETS]>,
    /// 256-set × 2-way (`512`-entry) 2-hit filter tracking recurring `in_place_only`
    /// `(cs_ptr, quick_desc_hash)` variants so 1-2-slot ping-pong variants promote
    /// into `keyed_set_idx` on their 2nd occurrence without polluting on one-shots.
    sb_snap_in_place_seen: Box<[[u64; 2]; 256]>,
    /// Reusable per-dispatch 16-byte SSBO descriptor scratch (zero stack memset).
    scratch_sb_descs: [[u8; 16]; TOTAL_CP_STORAGE_BUFFERS],
    /// Reusable per-dispatch decoded SSBO slot scratch paired with `scratch_sb_descs`.
    scratch_sb_slots: [SbSnapSlot; TOTAL_CP_STORAGE_BUFFERS],
    /// Reusable bulk-read scratch for the primary compute SSBO descriptor CB.
    scratch_sb_bulk: Box<[u8; BULK_CB_CAP]>,
    /// Reusable bulk-read scratch for an optional secondary compute SSBO CB.
    scratch_sb_bulk2: Box<[u8; BULK2_CB_CAP]>,
    /// 32-way MRU physically contiguous VA span cache for raw-pointer compute SSBOs.
    cp_contig_spans: [ContigSpan; CONTIG_SPAN_WAYS],
    /// 256-set × 2-way 64 KiB-granule verified mapped GPU VA span cache with
    /// 2 MiB forward lookahead for 16-byte NVN SSBOs missing the pool cache.
    cp_mapped_hash: Box<[MappedHashSet; CP_MAPPED_HASH_SETS]>,
    /// 256-slot direct-mapped cache tracking repeated multi-range 16-byte SSBOs
    /// to skip duplicate pool scans ahead of `set_compute_storage_buffer`.
    cp_sb_noncontig: Box<[NonContigSbEntry; CP_SB_NONCONTIG_SLOTS]>,
    /// 256-set × 2-way (512-entry) resolved 16-byte NVN compute SSBO cache
    /// holding contiguous `(pa, aligned_size, pool_cslot)` or `Arc<MultiRange>`
    /// so repeated 16B SSBO descriptors bypassing `sb_snap_table` or evicted
    /// from `BufferManager::cp_sb_pool` stay on the resolved fast path.
    cp_sb_va_cache: Box<[[CpSbVaEntry; 2]; CP_SB_VA_CACHE_SETS]>,
    /// Address of the last `&BufferManager` observed by this `ComputeClass` so
    /// switching managers (e.g. in tests) invalidates cached UBO/SSBO shadows.
    last_bm_ptr: usize,
    /// Last `BufferManager::rebind_generation()` observed on this channel; any
    /// advance resets the cached compute texture/pool shadow state.
    last_cp_rebind_gen: u64,
    /// Last `BufferManager::channel_rebind_generation()` observed on this
    /// channel; full channel switches mark `bda_l1_needs_rebind` so this
    /// channel re-publishes its cached L1 BDA without rebuilding the table.
    last_channel_rebind_gen: u64,
    /// Last `(gpu_va, max_id, sampler_index)` pushed to `TextureManager::set_compute_sampler_pool`.
    last_cp_sampler_pool: Option<(u64, i32, SamplerIndex)>,
    /// Last `(gpu_va, max_id)` pushed to `TextureManager::set_compute_texture_pool`.
    last_cp_texture_pool: Option<(u64, i32)>,
    /// Last texture buffer index pushed to `TextureManager::set_compute_texture_buffer_index`.
    last_cp_tbi: Option<i32>,
    /// Last compute program whose texture/image bindings were pushed to
    /// `TextureManager::set_compute_bindings_arc` (ABA-safe via [`Weak`]).
    last_cp_tex_program: Option<Weak<CachedShaderProgram>>,
    /// 32-entry direct-mapped cache of `Arc`-backed compute shader texture and
    /// image binding slices avoiding per-switch `Vec` copies.
    cp_shared_bindings: [Option<CachedCpShaderBindings>; CP_SHARED_BINDINGS_CACHE_LEN],
    /// Persistent 8-slot host-mapped 4 KiB page cache shared across compute
    /// `ComputeCbufReader` dispatches, keyed by `(slot_gen, cpu_remap_gen)`.
    cp_cbuf_page_cache: PersistentComputeCbufPageCache,
    /// Bitmask of compute CB slots referenced by `last_cp_tex_program`'s
    /// texture/sampler handles (`u32::MAX` falls back to the global UBO gen).
    last_cp_tex_cb_mask: u32,
    /// Bitmask of compute CB slots referenced by `last_cp_tex_program`'s
    /// storage-image handles (`u32::MAX` falls back to the global UBO gen).
    last_cp_img_cb_mask: u32,
    /// Direct-mapped 1024-slot 4 KiB page translations + buffer overlaps for inline QMD writes.
    last_qmd_pages: Box<[CachedPageOverlap; CACHED_PAGE_SLOTS]>,
    /// 4-way MRU weak cache of the physical buffer backing recent inline QMD writes.
    last_qmd_bufs: [CachedQmdBuf; 4],
    /// Direct-mapped 1024-slot 4 KiB page translations + buffer overlaps for `QMDv3` semaphore releases.
    last_rel_pages: Box<[CachedPageOverlap; CACHED_PAGE_SLOTS]>,
    /// 4-way MRU weak cache of the physical buffer backing recent `QMDv3` semaphore releases.
    last_rel_bufs: [CachedQmdBuf; 4],
    /// 4-way MRU cache of recent `SingleBufPa` semaphore inline-dirty spans
    /// `(buf_uid, fdg, unmapped_seq, pa_start, pa_end)` used to elide redundant
    /// `Buffer::precise_action` / global FDG bumps when the exact range is still
    /// covered in `buf`'s inline dirty span and `!buf.is_bda_exposed()`.
    last_rel_dirty_spans: [CachedRelDirtySpan; 4],
    /// Last `(shader_gpu_va, remap_gen)` verified mapped (`get_mapped_size >= 8`).
    last_valid_shader_va: (u64, u64),
    /// Last BDA page-table sync snapshot allowing consecutive BDA compute
    /// dispatches to skip redundant `sync_bda_page_table` calls when nothing
    /// affecting BDA tables changed.
    last_bda_sync_key: Option<BdaSyncKey>,
    /// Whether the sync recorded in `last_bda_sync_key` ran with `writes_raw = true`
    /// (all buffers overlaid in this channel's BDA page table).
    last_bda_writes_raw: bool,
    /// `bda_unoverlaid_gen_for_mm(mm_id)` captured when `last_bda_writes_raw` was
    /// recorded, invalidating write-capable hits only if this address space
    /// subsequently left a clean buffer unoverlaid.
    last_bda_unoverlaid_gen: u64,
    /// Cached 64-bit host `VkDeviceAddress` of this channel's BDA page-table L1
    /// directory from the most recent `sync_bda_page_table`.
    last_bda_l1_addr: u64,
    /// Whether a channel switch occurred since this channel last published
    /// `last_bda_l1_addr` to the shared `SupportBufferUpdater`.
    bda_l1_needs_rebind: bool,

    /// Last wall-clock instant a CPU-visible `QMDv3` semaphore release fired a
    /// readback `create_host_sync_if_needed(HostSyncFlags::NONE)`.
    last_rel_readback_instant: Option<std::time::Instant>,
    /// Frame number paired with `last_rel_readback_instant`.
    last_rel_readback_frame: u64,
    /// Context sync number when `maybe_sync_readback_on_release` last synced.
    last_rel_readback_sync: u64,
    /// Number of consecutive CPU-visible `QMDv3` releases whose readback host
    /// sync was coalesced inside the adaptive release sync window.
    rel_readback_suppressed: u32,
    /// Whether this compute channel has executed at least one readback-relevant
    /// writable dispatch (readback SSBO, writable BDA, or linear/readback
    /// storage image) since its last readback release sync; gates
    /// `maybe_sync_readback_on_release` so non-readback channels never trigger
    /// global readback syncs for other channels.
    has_pending_writable_dispatch: bool,
    /// Words of the inline upload in progress, kept to reuse the allocation.
    upload_words: Vec<i32>,
    /// Per-stage dispatch timing.
    diag: DispatchDiag,
}

impl<R: Renderer + 'static> ComputeClass<R> {
    /// Creates a new compute engine bound to `context` and `channel`.
    ///
    /// Mirrors C# `ComputeClass(GpuContext, GpuChannel, ThreedClass)` minus
    /// the 3D engine reference: the 3D interactions are routed through
    /// [`ComputeClassAction`] instead (see the type docs).
    pub fn new(context: Arc<GpuContext<R>>, channel: Arc<GpuChannel>) -> Self {
        Self {
            state: DeviceState::new(),
            i2m: InlineToMemoryClass::new(Arc::clone(&context), channel, false),
            context,
            pending_qmds: HashMap::new(),
            pending_hmma_tensor_chain: Vec::new(),
            confirmed_hmma_tensor_shaders: HashSet::new(),
            pending_hmma_chain_src_color: None,
            last_non_hmma_color_input: None,
            has_seen_hmma_shader: false,
            mapped_sizes: MappedSizeCache::new(),
            cp_ubo_bound_mask: 0,
            cp_ubo_slot_cache: [CP_UBO_SLOT_EMPTY; 8],
            cp_ubo_slot_buf_gen: [u64::MAX; 8],
            cp_ubo_slot_live: [const { None }; 8],
            cp_known_shaders: HashMap::new(),
            cached_backing_mm_id: 0,
            cached_backing_cpu_remap_gen: 0,
            cached_backing_host: None,
            cp_ssbo_slot_cache: [CP_SSBO_SLOT_EMPTY; TOTAL_CP_STORAGE_BUFFERS],
            cp_ssbo_slot_size: [0; TOTAL_CP_STORAGE_BUFFERS],
            cp_ssbo_cache_buf_gen: u64::MAX,
            sb_snap_table: (0..SB_SNAP_SETS)
                .map(|_| std::array::from_fn(|_| SbSnapWay::empty()))
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .ok()
                .expect("SB_SNAP_SETS"),
            sb_snap_in_place_seen: Box::new([[0u64; 2]; 256]),
            scratch_sb_descs: [[0u8; 16]; TOTAL_CP_STORAGE_BUFFERS],
            scratch_sb_slots: [const { SbSnapSlot::EMPTY }; TOTAL_CP_STORAGE_BUFFERS],
            scratch_sb_bulk: Box::new([0u8; BULK_CB_CAP]),
            scratch_sb_bulk2: Box::new([0u8; BULK2_CB_CAP]),
            cp_contig_spans: [ContigSpan::EMPTY; CONTIG_SPAN_WAYS],
            cp_mapped_hash: Box::new([MAPPED_HASH_SET_EMPTY; CP_MAPPED_HASH_SETS]),
            cp_sb_noncontig: Box::new([NonContigSbEntry::EMPTY; CP_SB_NONCONTIG_SLOTS]),
            cp_sb_va_cache: (0..CP_SB_VA_CACHE_SETS)
                .map(|_| [CpSbVaEntry::EMPTY, CpSbVaEntry::EMPTY])
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .ok()
                .expect("CP_SB_VA_CACHE_SETS"),
            last_bm_ptr: 0,
            last_cp_rebind_gen: u64::MAX,
            last_channel_rebind_gen: u64::MAX,
            last_cp_sampler_pool: None,
            last_cp_texture_pool: None,
            last_cp_tbi: None,
            last_cp_tex_program: None,
            cp_shared_bindings: [const { None }; CP_SHARED_BINDINGS_CACHE_LEN],
            cp_cbuf_page_cache: PersistentComputeCbufPageCache::new(),
            last_cp_tex_cb_mask: u32::MAX,
            last_cp_img_cb_mask: u32::MAX,
            last_qmd_pages: vec![CachedPageOverlap::EMPTY; CACHED_PAGE_SLOTS]
                .into_boxed_slice()
                .try_into()
                .ok()
                .expect("CACHED_PAGE_SLOTS"),
            last_qmd_bufs: [
                CachedQmdBuf::empty(),
                CachedQmdBuf::empty(),
                CachedQmdBuf::empty(),
                CachedQmdBuf::empty(),
            ],
            last_rel_pages: vec![CachedPageOverlap::EMPTY; CACHED_PAGE_SLOTS]
                .into_boxed_slice()
                .try_into()
                .ok()
                .expect("CACHED_PAGE_SLOTS"),
            last_rel_bufs: [
                CachedQmdBuf::empty(),
                CachedQmdBuf::empty(),
                CachedQmdBuf::empty(),
                CachedQmdBuf::empty(),
            ],
            last_rel_dirty_spans: [CachedRelDirtySpan::EMPTY; 4],
            last_valid_shader_va: (0, u64::MAX),
            last_bda_sync_key: None,
            last_bda_writes_raw: false,
            last_bda_unoverlaid_gen: 0,
            last_bda_l1_addr: 0,
            bda_l1_needs_rebind: false,

            last_rel_readback_instant: None,
            last_rel_readback_frame: u64::MAX,
            last_rel_readback_sync: u64::MAX,
            rel_readback_suppressed: 0,
            has_pending_writable_dispatch: false,
            upload_words: Vec::new(),
            diag: DispatchDiag::default(),
        }
    }

    /// Arms paced `POLLED_BDA` submission tracking for a
    /// `cs.uses_global_bda_write` dispatch without tripping immediate
    /// `POLLED_COUNTER` forced submits on every intra-frame syncpoint shim.
    #[inline]
    fn note_bda_polled_results(cur_frame: u64) {
        semaphore_updater::note_polled_bda(cur_frame);
    }

    /// Tracks recurring `(cs_ptr, quick_desc_hash)` variants taking the
    /// `in_place_only` partial-diff path; returns `true` on the 2nd+ occurrence
    /// so recurring 1-2-slot ping-pong variants promote into `keyed_set_idx`.
    #[inline]
    fn note_sb_snap_in_place_hash(&mut self, cs_ptr: usize, quick_desc_hash: u64) -> bool {
        let mut key = (cs_ptr as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ quick_desc_hash.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        if key == 0 {
            key = 1;
        }
        let set = ((key ^ (key >> 32)) as usize) & 255;
        let ways = &mut self.sb_snap_in_place_seen[set];
        if ways[0] == key {
            return true;
        }
        if ways[1] == key {
            ways.swap(0, 1);
            return true;
        }
        ways[1] = ways[0];
        ways[0] = key;
        false
    }

    /// Rate-limits readback host sync creation on `QMDv3` semaphore releases
    /// when this channel has pending readback work and `pending_readback_sync`
    /// is armed: `200 us / 8` suppressed releases when `urgent` (a recent
    /// compute readback stall occurred within 4 frames), or `4 ms / 128`
    /// suppressed releases when non-urgent (always syncing on frame change),
    /// preventing guest readback stalls while bounding redundant release sync
    /// storms.
    #[inline]
    fn maybe_sync_readback_on_release(&mut self, context: &GpuContext<R>, urgent: bool) {
        const URGENT_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_micros(200);
        const URGENT_MAX_SUPPRESSED: u32 = 8;
        const RELAXED_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(4);
        const RELAXED_MAX_SUPPRESSED: u32 = 128;

        let cur_frame = context.frame_number();
        let cur_sync = context.sync_number();
        if cur_sync != self.last_rel_readback_sync && self.last_rel_readback_instant.is_some() {
            // Another sync (e.g. syncpoint / wait_sync / 3D pass) already flushed
            // earlier work since our last release sync; start a fresh burst window.
            self.last_rel_readback_sync = cur_sync;
            self.rel_readback_suppressed = 0;
        }
        let (min_interval, max_suppressed) = if urgent {
            (URGENT_MIN_INTERVAL, URGENT_MAX_SUPPRESSED)
        } else {
            (RELAXED_MIN_INTERVAL, RELAXED_MAX_SUPPRESSED)
        };
        let should_sync = cur_frame != self.last_rel_readback_frame
            || self.rel_readback_suppressed >= max_suppressed
            || self
                .last_rel_readback_instant
                .is_none_or(|t| t.elapsed() >= min_interval);
        if should_sync {
            context.create_host_sync_if_needed(crate::synchronization::HostSyncFlags::NONE);
            self.last_rel_readback_instant = Some(std::time::Instant::now());
            self.last_rel_readback_frame = cur_frame;
            self.last_rel_readback_sync = context.sync_number();
            self.rel_readback_suppressed = 0;
            self.has_pending_writable_dispatch = false;
        } else {
            self.rel_readback_suppressed = self.rel_readback_suppressed.saturating_add(1);
        }
    }

    /// Looks up or populates cached `Arc`-backed compute texture and image
    /// binding slices for `cs` so shader switches use zero-copy
    /// `set_compute_bindings_arc`.
    fn get_or_cache_compute_bindings(
        &mut self,
        cs: &Arc<CachedShaderProgram>,
    ) -> (&Arc<[TextureBindingInfo]>, &Arc<[TextureBindingInfo]>) {
        static EMPTY_BINDINGS: std::sync::OnceLock<Arc<[TextureBindingInfo]>> =
            std::sync::OnceLock::new();
        let ptr = Arc::as_ptr(cs);
        let idx =
            (((ptr as usize) >> 5).wrapping_mul(0x9E37_79B9)) & (CP_SHARED_BINDINGS_CACHE_LEN - 1);
        let slot = &mut self.cp_shared_bindings[idx];
        let hit = slot
            .as_ref()
            .is_some_and(|e| e.program.strong_count() > 0 && std::ptr::eq(e.program.as_ptr(), ptr));
        if !hit {
            let empty = EMPTY_BINDINGS.get_or_init(|| Arc::from([]));
            let textures = cs
                .bindings
                .texture_bindings
                .first()
                .filter(|v| !v.is_empty())
                .map_or_else(|| Arc::clone(empty), |v| Arc::from(v.as_slice()));
            let images = cs
                .bindings
                .image_bindings
                .first()
                .filter(|v| !v.is_empty())
                .map_or_else(|| Arc::clone(empty), |v| Arc::from(v.as_slice()));
            *slot = Some(CachedCpShaderBindings {
                program: Arc::downgrade(cs),
                textures,
                images,
            });
        }
        let entry = slot.as_ref().expect("populated above");
        (&entry.textures, &entry.images)
    }

    /// Computes the fine-grained compute storage-image tracking mode:
    /// - `None` whenever `!uses_hmma && !self.has_seen_hmma_shader` (or when
    ///   DLSS HLE replacement is disabled for non-`HMMA` shaders), skipping all
    ///   per-dispatch `Arc::clone` traffic into `read_images`/`written_images`.
    /// - `All` during `HMMA` shaders or active `>= 2`-pass `HMMA` tensor chains.
    /// - `ColorInputsOnly` otherwise (only images matching `best_compute_color_input`).
    #[inline]
    fn compute_image_track_mode(
        &self,
        uses_hmma: bool,
        allow_replace: bool,
    ) -> ComputeImageTrackMode {
        if !uses_hmma && !self.has_seen_hmma_shader {
            ComputeImageTrackMode::None
        } else if uses_hmma || (allow_replace && self.pending_hmma_tensor_chain.len() >= 2) {
            ComputeImageTrackMode::All
        } else if allow_replace && self.has_seen_hmma_shader {
            ComputeImageTrackMode::ColorInputsOnly
        } else {
            ComputeImageTrackMode::None
        }
    }

    /// Records the inline uploads of this engine in `guest_writes` from now on.
    /// Has to be the journal of the [`StateUpdaterDeps`] used for dispatches.
    pub fn share_guest_writes(&mut self, guest_writes: &Arc<GuestWriteJournal>) {
        self.i2m.share_guest_writes(Arc::clone(guest_writes));
    }

    /// Reads a compute-class register at byte `offset`
    /// (C# `ComputeClass.Read`).
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        self.state.read(offset)
    }

    /// Writes a compute-class register and runs the register's side effect
    /// (C# `ComputeClass.Write` + its `RwCallback` table).
    ///
    /// Returns the action the caller must perform, if any.
    pub fn write(&mut self, offset: i32, data: i32) -> ComputeClassAction {
        self.write_inner(offset, data, None)
    }

    /// Fast path for contiguous increasing Ampere inline-QMD bursts inside
    /// `0x0318..=0x041C` (`SET_INLINE_QMD_ADDRESS_A/B` +
    /// `NVC7C0_LOAD_INLINE_QMD_DATA(0..63)`): copies all words into
    /// `self.state` with one `copy_from_slice`, returning
    /// [`ComputeClassAction::DispatchInlineQmd`] iff the final word (`0x041C`)
    /// was written.
    #[inline]
    pub fn try_write_inline_qmd_slice(
        &mut self,
        start_byte_offset: i32,
        data: &[i32],
    ) -> Option<ComputeClassAction> {
        const INLINE_QMD_BLOCK_START: usize = 0x0318;
        const INLINE_QMD_LAST: usize = 0x041c;
        const INLINE_QMD_BLOCK_WORDS: usize = 66;

        let start = usize::try_from(start_byte_offset).ok()?;
        if data.is_empty() || start < INLINE_QMD_BLOCK_START || (start & 3) != 0 {
            return None;
        }
        let word_idx = (start - INLINE_QMD_BLOCK_START) >> 2;
        let word_end = word_idx.checked_add(data.len())?;
        if word_end > INLINE_QMD_BLOCK_WORDS {
            return None;
        }
        let dst = self
            .state
            .field_mut::<[i32; INLINE_QMD_BLOCK_WORDS]>(INLINE_QMD_BLOCK_START);
        dst[word_idx..word_end].copy_from_slice(data);
        let last_off = INLINE_QMD_BLOCK_START + (word_end - 1) * 4;
        Some(if last_off == INLINE_QMD_LAST {
            ComputeClassAction::DispatchInlineQmd
        } else {
            ComputeClassAction::None
        })
    }

    /// Writes a compute-class register while keeping the GPU buffer and texture
    /// caches coherent for embedded inline-to-memory transfers.
    pub fn write_with_caches(
        &mut self,
        offset: i32,
        data: i32,
        buffer_cache: &mut crate::memory::BufferCache,
        texture_cache: &mut crate::image::texture_cache::TextureCache<R>,
    ) -> ComputeClassAction {
        self.write_inner(offset, data, Some((buffer_cache, texture_cache)))
    }

    fn write_inner(
        &mut self,
        offset: i32,
        data: i32,
        caches: Option<(
            &mut crate::memory::BufferCache,
            &mut crate::image::texture_cache::TextureCache<R>,
        )>,
    ) -> ComputeClassAction {
        self.state.write(offset, data);

        use core::mem::offset_of;
        const AMPERE_REPORT_SEMAPHORE_EXECUTE: usize = 0x0168;
        const LEGACY_REPORT_SEMAPHORE_D: usize = 0x1b0c;
        const WAIT_FOR_IDLE: usize = offset_of!(ComputeClassState, wait_for_idle);
        const LAUNCH_DMA: usize = offset_of!(ComputeClassState, launch_dma);
        const LOAD_INLINE_DATA: usize = offset_of!(ComputeClassState, load_inline_data);
        const INVALIDATE_SHADER_CACHES: usize =
            offset_of!(ComputeClassState, invalidate_shader_caches);
        const INVALIDATE_SHADER_CACHES_NO_WFI: usize =
            offset_of!(ComputeClassState, invalidate_shader_caches_no_wfi);
        // Data (bit 4) and constant (bit 12) cache bits of both registers.
        const INVALIDATE_DATA_OR_CONSTANT: i32 = (1 << 4) | (1 << 12);
        const SEND_SIGNALING_PCAS_B: usize = offset_of!(ComputeClassState, send_signaling_pcas_b);
        const SEND_SIGNALING_PCAS2_B: usize = 0x02c0;
        const LOAD_INLINE_QMD_DATA_LAST: usize = 0x041c;

        let Ok(offset) = usize::try_from(offset) else {
            return ComputeClassAction::None;
        };
        match offset {
            AMPERE_REPORT_SEMAPHORE_EXECUTE => ComputeClassAction::ReportAmpereSemaphore(data),
            LEGACY_REPORT_SEMAPHORE_D => ComputeClassAction::ReportLegacySemaphore(data),
            WAIT_FOR_IDLE => {
                self.invalidate_shader_data_cache();
                ComputeClassAction::None
            }
            INVALIDATE_SHADER_CACHES | INVALIDATE_SHADER_CACHES_NO_WFI => {
                if data & INVALIDATE_DATA_OR_CONSTANT != 0 {
                    self.invalidate_shader_data_cache();
                }
                ComputeClassAction::None
            }
            LAUNCH_DMA => {
                self.launch_dma(data);
                ComputeClassAction::None
            }
            // The single-register inline-data path pushes exactly one word
            // (mirrors C# `LoadInlineData(int)` -> `_i2mClass.LoadInlineData(int)`).
            LOAD_INLINE_DATA => {
                if let Some((bc, tc)) = caches {
                    self.i2m.load_inline_data_with_caches(&[data], bc, tc);
                } else {
                    self.i2m.load_inline_data(&[data]);
                }
                ComputeClassAction::None
            }
            SEND_SIGNALING_PCAS_B => ComputeClassAction::SendSignalingPcasB,
            SEND_SIGNALING_PCAS2_B => {
                let action = (data as u32) & 0xF;
                if matches!(action, 2 | 3 | 7 | 9 | 0xA | 0xB | 0xC) {
                    ComputeClassAction::SendSignalingPcas2B(action)
                } else {
                    ComputeClassAction::None
                }
            }
            LOAD_INLINE_QMD_DATA_LAST => ComputeClassAction::DispatchInlineQmd,
            _ => ComputeClassAction::None,
        }
    }

    /// Makes prior writes visible to the shaders of later dispatches, the side
    /// effect of a `WaitForIdle` write, of `InvalidateShaderCaches` and
    /// `InvalidateShaderCachesNoWfi` writes that select the data or constant
    /// cache, and of QMDs that invalidate the shader data cache.
    fn invalidate_shader_data_cache(&self) {
        self.context
            .renderer()
            .pipeline()
            .invalidate_shader_data_cache();
    }

    /// Executes an Ampere `NVC7C0_REPORT_SEMAPHORE_EXECUTE` (`0x0168`) write.
    pub fn report_ampere_semaphore(&self, argument: i32, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
    {
        let payload_lo = self.state.field::<u32>(0x0158);
        let payload_hi = self.state.field::<u32>(0x015c);
        let addr_lo = self.state.field::<u32>(0x0160);
        let addr_hi = self.state.field::<u32>(0x0164) & 0x1_FFFF;
        let gpu_va = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
        semaphore_updater::report_ampere(
            deps.context,
            deps.memory_manager,
            deps.guest_writes,
            argument,
            gpu_va,
            payload_lo,
            payload_hi,
            deps.texture_manager.render_target_scale(),
            true,
        );
    }

    /// Executes a compute `SET_REPORT_SEMAPHORE_D` (`0x1B0C`) write (used by
    /// both Maxwell `0xB1C0` and Ampere `0xC7C0`, including Tegra Orin
    /// syncpoint shim increments at `0xF0_0000_0000 + sp_id * 0x1000`).
    pub fn report_legacy_semaphore(&self, argument: i32, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
    {
        let addr_hi = self.state.field::<u32>(0x1b00) & 0x1_FFFF;
        let addr_lo = self.state.field::<u32>(0x1b04);
        let payload = self.state.field::<u32>(0x1b08);
        let gpu_va = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
        let ctrl = argument as u32;
        let operation = ctrl & 0x3;
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some()) {
            eprintln!(
                "[compute-sem] gpu_va={gpu_va:#x} payload={payload:#x} ctrl={ctrl:#x} op={operation} mapped={}",
                deps.memory_manager.is_mapped(gpu_va)
            );
        }
        if operation != 0 {
            // Only RELEASE (0) writes memory / increments syncpoints.
            return;
        }
        if let Some(sp_id) = crate::synchronization::try_decode_syncpt_shim(gpu_va) {
            semaphore_updater::increment_syncpoint(
                deps.context,
                deps.memory_manager,
                deps.guest_writes,
                sp_id,
            );
            return;
        }
        if gpu_va == 0 || !deps.memory_manager.is_mapped(gpu_va) {
            return;
        }
        let one_word = ((ctrl >> 28) & 1) != 0;
        let reduction_enable = ((ctrl >> 3) & 1) != 0;
        let final_val = if reduction_enable {
            let mem: u32 = unsafe { deps.memory_manager.read_val(gpu_va, false) };
            let op = (ctrl >> 9) & 0x7;
            let signed = ((ctrl >> 17) & 0x3) == 1;
            match op {
                0 => mem.wrapping_add(payload),
                1 => {
                    if signed {
                        (mem as i32).min(payload as i32) as u32
                    } else {
                        mem.min(payload)
                    }
                }
                2 => {
                    if signed {
                        (mem as i32).max(payload as i32) as u32
                    } else {
                        mem.max(payload)
                    }
                }
                3 => {
                    if mem < payload {
                        mem.wrapping_add(1)
                    } else {
                        0
                    }
                }
                4 => {
                    if mem > 0 && mem <= payload {
                        mem.wrapping_sub(1)
                    } else {
                        payload
                    }
                }
                5 => mem & payload,
                6 => mem | payload,
                _ => mem ^ payload,
            }
        } else {
            payload
        };
        deps.context
            .create_host_sync_if_needed(crate::synchronization::HostSyncFlags::NONE);
        deps.memory_manager.mark_report_page(gpu_va);
        if one_word {
            deps.memory_manager
                .write_tracked_resource(gpu_va, &final_val.to_le_bytes());
        } else {
            let mut buf = [0u8; 16];
            buf[0..4].copy_from_slice(&final_val.to_le_bytes());
            buf[8..16].copy_from_slice(&deps.context.get_timestamp().to_le_bytes());
            deps.memory_manager.write_tracked_resource(gpu_va, &buf);
        }
        deps.guest_writes.record_semaphore_release(
            deps.memory_manager,
            gpu_va,
            if one_word { 4 } else { 16 },
            u64::from(final_val),
        );
    }

    /// Pushes a block of inline data words to the embedded inline-to-memory
    /// engine (C# `ComputeClass.LoadInlineData(ReadOnlySpan<int>)`, the
    /// GPFIFO fast inline-data path).
    pub fn load_inline_data(&mut self, data: &[i32]) {
        self.i2m.load_inline_data(data);
    }

    /// Pushes a block of inline data words to the embedded inline-to-memory
    /// engine, keeping the GPU buffer and texture caches coherent.
    pub fn load_inline_data_with_caches(
        &mut self,
        data: &[i32],
        buffer_cache: &mut crate::memory::BufferCache,
        texture_cache: &mut crate::image::texture_cache::TextureCache<R>,
    ) {
        self.i2m
            .load_inline_data_with_caches(data, buffer_cache, texture_cache);
    }

    /// Executes Ampere NVN2 `slot=0x3d`, reading trailing words from a zero-copy
    /// [`macro_hle::MacroArgs`] stream, and returns the destination GPU VA.
    pub fn upload_inline_ubo_args(
        &mut self,
        arg0: i32,
        args: &mut macro_hle::MacroArgs<'_>,
        shared: &Mme2SharedState,
        buffer_cache: &mut crate::memory::BufferCache,
        texture_cache: &mut crate::image::texture_cache::TextureCache<R>,
    ) -> u64 {
        let mut words = std::mem::take(&mut self.upload_words);
        let address = macro_hle::ampere_compute_upload_inline_ubo_core_args(
            arg0,
            args,
            shared,
            |offset, value| {
                let _ = self.write(offset, value);
            },
            &mut words,
        );
        self.load_inline_data_with_caches(&words, buffer_cache, texture_cache);
        self.upload_words = words;
        address
    }

    /// Executes Ampere NVN2 `slot=0x3d`, which uploads constants ahead of a
    /// dispatch, and returns the GPU virtual address they were uploaded to.
    pub fn upload_inline_ubo(
        &mut self,
        arg0: i32,
        fifo: &mut VecDeque<FifoWord>,
        shared: &Mme2SharedState,
        buffer_cache: &mut crate::memory::BufferCache,
        texture_cache: &mut crate::image::texture_cache::TextureCache<R>,
    ) -> u64 {
        let mut args = macro_hle::MacroArgs::from_fifo(fifo);
        self.upload_inline_ubo_args(arg0, &mut args, shared, buffer_cache, texture_cache)
    }

    /// Executes Ampere NVN2 `slot=0x44` (`AmpereComputePatchAndScheduleQmd`)
    /// from a zero-copy [`macro_hle::MacroArgs`] stream: patches QMD `r4` via
    /// two batched I2M transfers, schedules QMD `r3` (`action=3`), records
    /// `dram[0x390] = r3`, and decrements dependence on QMD `r4` (`action=7`).
    ///
    /// Same caller obligations as for [`Self::dispatch_compute`].
    pub fn patch_and_schedule_qmd_args(
        &mut self,
        arg0: i32,
        args: &mut macro_hle::MacroArgs<'_>,
        shared: &mut Mme2SharedState,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        let p = macro_hle::decode_ampere_compute_patch_and_schedule_qmd_args(arg0, args, shared);
        deps.context.note_guest_barrier(GuestBarrier::EngineSwitch);
        // 1) I2M write 1 word [a0] to ((r4 << 8) | 0x68).
        self.state.write(0x0180, 4);
        self.state.write(0x0184, 1);
        self.state.write(0x0188, p.addr_hi);
        self.state.write(0x018C, p.addr_lo_68);
        self.state.write(0x01B0, 0x1041);
        self.launch_dma(0x1041);
        self.state.write(0x01B4, p.word0);
        self.load_inline_data_with_caches(&[p.word0], deps.buffer_cache, deps.texture_cache);
        // 2) I2M write 3 words [a1, packed_ctrl, a3] to ((r4 << 8) | 0xD0).
        self.state.write(0x0180, 12);
        self.state.write(0x0184, 1);
        self.state.write(0x0188, p.addr_hi);
        self.state.write(0x018C, p.addr_lo_d0);
        self.state.write(0x01B0, 0x1041);
        self.launch_dma(0x1041);
        self.state.write(0x01B4, p.tail_words[2]);
        self.load_inline_data_with_caches(&p.tail_words, deps.buffer_cache, deps.texture_cache);
        // 3) Schedule QMD r3 (action=3).
        self.state.write(0x02B4, p.schedule_qmd as i32);
        self.state.write(0x02C0, 3);
        self.dispatch_pcas2(3, deps);
        // 4) Record r3 in MME2 DRAM & decrement dependence on QMD r4 (action=7).
        self.state.write(0x02B4, p.target_qmd as i32);
        shared.dram_write(0x390, p.schedule_qmd);
        self.state.write(0x02C0, 7);
        self.dispatch_pcas2(7, deps);
    }

    /// Executes Ampere NVN2 `slot=0x44` (`AmpereComputePatchAndScheduleQmd`)
    /// from a `VecDeque<FifoWord>` argument stream.
    ///
    /// Same caller obligations as for [`Self::dispatch_compute`].
    pub fn patch_and_schedule_qmd(
        &mut self,
        arg0: i32,
        fifo: &mut VecDeque<FifoWord>,
        shared: &mut Mme2SharedState,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        let mut args = macro_hle::MacroArgs::from_fifo(fifo);
        self.patch_and_schedule_qmd_args(arg0, &mut args, shared, deps);
    }

    /// Executes Ampere NVN2 `slot=0x3b` from a zero-copy [`macro_hle::MacroArgs`]
    /// stream: loads an inline QMD and dispatches it like
    /// [`Self::dispatch_inline_qmd_indirect`].
    ///
    /// Same caller obligations as for [`Self::dispatch_compute`].
    pub fn load_and_dispatch_inline_qmd_args(
        &mut self,
        arg0: i32,
        args: &mut macro_hle::MacroArgs<'_>,
        shared: &Mme2SharedState,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        let registers = macro_hle::ampere_dispatch_inline_qmd_core_args(arg0, args, shared);
        // The registers have no side effects of their own, but a later QMD may be
        // loaded only in part.
        *self
            .state
            .field_mut::<[i32; macro_hle::INLINE_QMD_REGISTER_COUNT]>(
                macro_hle::INLINE_QMD_REGISTERS_START as usize,
            ) = registers;
        let qmd = ComputeQmd::from_words(registers[1..].try_into().expect("64 QMD words"));
        self.write_and_dispatch_inline_qmd(&qmd, shared.indirect_grid_gpu_va(), deps);
    }

    /// Executes Ampere NVN2 `slot=0x3b`: loads an inline QMD and dispatches it like
    /// [`Self::dispatch_inline_qmd_indirect`].
    ///
    /// Same caller obligations as for [`Self::dispatch_compute`].
    pub fn load_and_dispatch_inline_qmd(
        &mut self,
        arg0: i32,
        fifo: &mut VecDeque<FifoWord>,
        shared: &Mme2SharedState,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        let mut args = macro_hle::MacroArgs::from_fifo(fifo);
        self.load_and_dispatch_inline_qmd_args(arg0, &mut args, shared, deps);
    }

    /// Launches the inline-to-memory DMA copy, the side effect of a
    /// `LaunchDma` register write (C# `ComputeClass.LaunchDma`).
    ///
    /// The compute register file is reinterpreted as the inline-to-memory
    /// register file -- the C# `Unsafe.As<ComputeClassState,
    /// InlineToMemoryClassState>` -- and handed to the embedded engine.
    fn launch_dma(&mut self, argument: i32) {
        // Compile-time guard for the reinterpret: the I2M register view must
        // fit entirely within the compute register file it aliases.
        const _: () = assert!(
            core::mem::size_of::<InlineToMemoryClassState>()
                <= core::mem::size_of::<ComputeClassState>(),
        );
        // By reference, as there are several launches per dispatch.
        let i2m_state = self.state.field_mut::<InlineToMemoryClassState>(0);
        self.i2m.launch_dma_from_state(i2m_state, argument);
    }

    /// Executes the full Maxwell compute dispatch for `SendSignalingPcasB`,
    /// mirroring C# `ComputeClass.SendSignalingPcasB` (`ComputeClass.cs:102-206`).
    ///
    /// Caller must run `perform_deferred_draws()` and `flush_ubo_dirty()` before
    /// calling this, and `notify_compute_dispatch()` on the 3D engine after.
    pub fn dispatch_compute(&mut self, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
        R::Program: 'static,
    {
        use core::mem::offset_of;
        let read_u32 = |off: usize| self.state.field::<u32>(off);
        let mut qmd_va = u64::from(read_u32(offset_of!(ComputeClassState, send_pcas_a))) << 8;
        let mut chain_steps = 0usize;
        while qmd_va != 0 && chain_steps < 64 {
            chain_steps += 1;
            if deps.memory_manager.translate(qmd_va) == PTE_UNMAPPED {
                return;
            }
            // SAFETY: `ComputeQmd` is a `#[repr(C)]` array of 64 `i32` words (all bit patterns valid).
            let qmd: ComputeQmd =
                unsafe { deps.memory_manager.read_val::<ComputeQmd>(qmd_va, true) };
            self.dispatch_single_qmd(&qmd, deps);

            if qmd.dependent_qmd_schedule_enable() && qmd.dependent_qmd_pointer() != 0 {
                qmd_va = u64::from(qmd.dependent_qmd_pointer() as u32) << 8;
            } else {
                break;
            }
        }
    }

    /// Executes an Ampere `NVC7C0_LOAD_INLINE_QMD_DATA(0..63)` (`0x0320..=0x041C`)
    /// inline QMD dispatch, optionally writing the 256-byte QMD back to
    /// `SET_INLINE_QMD_ADDRESS_A/B` (`0x0318`/`0x031C`) when mapped.
    pub fn dispatch_inline_qmd(&mut self, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
        R::Program: 'static,
    {
        self.dispatch_inline_qmd_indirect(None, deps);
    }

    /// Like [`Self::dispatch_inline_qmd`], optionally executing the root QMD
    /// via GPU-driven `vkCmdDispatchIndirect` from a 12-byte GPU-written
    /// `[grid_x, grid_y, grid_z]` buffer at `indirect_grid_gpu_va` (installed by
    /// Ampere NVN2 `slot=0x3a` `SetComputeIndirectGrid`).
    pub fn dispatch_inline_qmd_indirect(
        &mut self,
        indirect_grid_gpu_va: Option<u64>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        let qmd = ComputeQmd::from_words(self.state.field::<[i32; 64]>(0x0320));
        self.write_and_dispatch_inline_qmd(&qmd, indirect_grid_gpu_va, deps);
    }

    /// Writes an inline QMD back to its address in guest memory, and dispatches it.
    fn write_and_dispatch_inline_qmd(
        &mut self,
        qmd: &ComputeQmd,
        indirect_grid_gpu_va: Option<u64>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        let addr_a = self.state.field::<u32>(0x0318);
        let addr_b = self.state.field::<u32>(0x031c);
        let qmd_va = ((u64::from(addr_a) << 32) | u64::from(addr_b)) << 8;

        self.diag.start();
        if qmd_va != 0 {
            let page_va = qmd_va & !0xFFF;
            let page_off = qmd_va & 0xFFF;
            let remap_gen = deps.memory_manager.remap_generation();
            let removal_gen = deps.buffer_cache.removal_generation();
            let struct_gen = deps.buffer_cache.structure_generation();
            let (entry, missed) = lookup_or_cache_page(
                &mut self.last_qmd_pages,
                page_va,
                remap_gen,
                removal_gen,
                struct_gen,
                deps.memory_manager,
                deps.buffer_cache,
            );
            self.diag.qmd_page_misses += u64::from(missed);
            let page_pa = entry.page_pa;
            if page_pa != PTE_UNMAPPED {
                const _: () = assert!(core::mem::size_of::<ComputeQmd>() == 256);
                #[cfg(target_endian = "little")]
                // SAFETY: `ComputeQmd` is a `#[repr(C)]` array of 64 `i32`
                // words with no padding, identical to little-endian guest
                // QMD bytes on little-endian hosts.
                let bytes: &[u8] = unsafe {
                    core::slice::from_raw_parts(
                        std::ptr::from_ref(qmd).cast::<u8>(),
                        core::mem::size_of::<ComputeQmd>(),
                    )
                };
                #[cfg(not(target_endian = "little"))]
                let bytes_owned = qmd.to_le_bytes();
                #[cfg(not(target_endian = "little"))]
                let bytes: &[u8] = &bytes_owned;
                let qmd_pa = page_pa + page_off;
                let qmd_end = qmd_pa.saturating_add(bytes.len() as u64);
                debug_assert!(page_off + (bytes.len() as u64) <= 0x1000);
                // The guest memory always has to be up to date, as another QMD may
                // refer to this one. Signaling the write is only of use to buffers
                // though, and few of the QMDs written for each dispatch are in one.
                let page_overlaps_buf = entry.overlaps_buf;
                self.diag.qmd_ov_page += u64::from(page_overlaps_buf);
                let single_buf_overlap = page_overlaps_buf
                    && qmd_pa >= entry.ov_buf_start
                    && qmd_end <= entry.ov_buf_end;
                let overlaps_buf = if !page_overlaps_buf {
                    false
                } else if single_buf_overlap {
                    true
                } else {
                    let sub_bit = 1u16 << ((page_off >> 8) as u32);
                    if (entry.checked_256_mask & sub_bit) != 0 {
                        (entry.overlap_256_mask & sub_bit) != 0
                    } else {
                        let ov = deps
                            .buffer_cache
                            .has_physical_buffer_overlap(qmd_pa, bytes.len() as u64);
                        entry.checked_256_mask |= sub_bit;
                        if ov {
                            entry.overlap_256_mask |= sub_bit;
                        }
                        ov
                    }
                };
                self.diag.qmd_ov_256 += u64::from(overlaps_buf);
                let mut handled_single_buf = false;
                if !qmd.v3_dependent_qmd0_enable() && single_buf_overlap {
                    // The 256-byte QMD lies strictly inside one cached physical buffer:
                    // write directly to guest RAM and invoke `Buffer::precise_action`
                    // (identical dirtying to `write_tracked_resource`, including BDA
                    // dirty-queue enqueuing when `buf.is_bda_exposed()`, without global
                    // `MemoryTracking` lock contention or whole-page flush false positives).
                    if let Some(buf) = lookup_qmd_buf(
                        &mut self.last_qmd_bufs,
                        deps.buffer_cache,
                        removal_gen,
                        qmd_pa,
                        qmd_end,
                    ) {
                        deps.memory_manager
                            .physical()
                            .write_untracked(qmd_pa, bytes);
                        handled_single_buf = buf.address() <= qmd_pa
                            && buf.end_address() >= qmd_end
                            && buf.precise_action(qmd_pa, bytes.len() as u64, true);
                    } else {
                        deps.memory_manager
                            .physical()
                            .write_tracked_resource(qmd_pa, bytes);
                    }
                } else if qmd.v3_dependent_qmd0_enable() || overlaps_buf {
                    // `qmd_va` is 256-byte aligned so `bytes` (256 B) stays within `page_va`;
                    // writing directly to `qmd_pa` skips redundant VA->PA translation.
                    deps.memory_manager
                        .physical()
                        .write_tracked_resource(qmd_pa, bytes);
                } else {
                    // `qmd_va` is 256-byte aligned so `bytes` (256 B) stays within `page_va`.
                    deps.memory_manager
                        .physical()
                        .write_untracked(qmd_pa, bytes);
                }
                if overlaps_buf && !handled_single_buf {
                    // `qmd_va` is 256-byte aligned and stays within `page_va`, so
                    // recording `qmd_pa` directly skips a redundant GPU page-table walk.
                    deps.guest_writes.record(qmd_pa, bytes.len() as u64);
                }
            }
        }
        self.diag.end_stage(DispatchStage::QmdWrite);
        self.run_pcas2_queue(qmd_va, Some(qmd), 2, indirect_grid_gpu_va, deps);
    }

    /// Executes an Ampere `NVC7C0_SEND_SIGNALING_PCAS2_B` (`0x02C0`) scheduling
    /// or dependence-counter action against the QMD in `SEND_PCAS_A`.
    ///
    /// Supports both Maxwell `QMDv2` and Ampere `NVC7C0_QMDV03_00` dependence
    /// graphs (including release-only semaphore QMDs and chained
    /// `DEPENDENT_QMD0` `DECREMENT_DEPENDENCE` / `SCHEDULE` actions).
    pub fn dispatch_pcas2(&mut self, action: u32, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
        R::Program: 'static,
    {
        use core::mem::offset_of;
        let root_va = u64::from(
            self.state
                .field::<u32>(offset_of!(ComputeClassState, send_pcas_a)),
        ) << 8;
        if root_va == 0 {
            return;
        }
        self.run_pcas2_queue(root_va, None, action, None, deps);
    }

    fn run_pcas2_queue(
        &mut self,
        root_va: u64,
        mut inline_root: Option<&ComputeQmd>,
        action: u32,
        mut root_indirect_grid_va: Option<u64>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        static GPU_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let gpu_trace = *GPU_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_TRACE").is_some());

        // Zero-allocation fast path for the overwhelmingly common non-chained
        // inline Ampere QMDv3 dispatch: skips `VecDeque` allocation, `HashMap`
        // probe, and 256-byte `ComputeQmd` value copies.
        if !gpu_trace {
            if let Some(qmd) = inline_root {
                if qmd.is_qmd_v3()
                    && matches!(action, 2 | 3 | 9 | 0xA | 0xB)
                    && qmd.v3_dependence_counter() == 0
                    && self.pending_qmds.is_empty()
                    && (!qmd.v3_dependent_qmd0_enable() || qmd.v3_dependent_qmd0_pointer() == 0)
                {
                    self.dispatch_single_qmd_v3(qmd, root_indirect_grid_va, deps);
                    return;
                }
            }
        }

        let mut queue: VecDeque<(u64, u32)> = VecDeque::new();
        queue.push_back((root_va, action));

        let mut steps = 0usize;
        while let Some((qmd_va, act)) = queue.pop_front() {
            if steps >= 64 {
                break;
            }
            steps += 1;
            let loaded_qmd: ComputeQmd;
            let qmd: &ComputeQmd = if let Some(inline_qmd) = inline_root.take() {
                inline_qmd
            } else {
                if qmd_va == 0 || deps.memory_manager.translate(qmd_va) == PTE_UNMAPPED {
                    continue;
                }
                // SAFETY: `ComputeQmd` is a `#[repr(C)]` array of 64 `i32` words.
                loaded_qmd = unsafe { deps.memory_manager.read_val::<ComputeQmd>(qmd_va, true) };
                &loaded_qmd
            };

            if !qmd.is_qmd_v3() {
                if matches!(act, 2 | 3 | 9 | 0xA | 0xB) {
                    self.dispatch_single_qmd(qmd, deps);
                    if qmd.dependent_qmd_schedule_enable() && qmd.dependent_qmd_pointer() != 0 {
                        let next_va = u64::from(qmd.dependent_qmd_pointer() as u32) << 8;
                        queue.push_back((next_va, 2));
                    }
                }
                continue;
            }

            let should_execute = match act {
                // SCHEDULE / INVALIDATE_COPY_SCHEDULE / PREFETCH_SCHEDULE
                2 | 3 | 9 | 0xA | 0xB => {
                    let dep = qmd.v3_dependence_counter();
                    if dep == 0 {
                        if !self.pending_qmds.is_empty() {
                            self.pending_qmds.remove(&qmd_va);
                        }
                        true
                    } else {
                        self.pending_qmds.insert(qmd_va, dep);
                        false
                    }
                }
                // DECREMENT_DEPENDENCE
                7 => {
                    let rem = if let Some(cur) = self.pending_qmds.get_mut(&qmd_va) {
                        *cur = cur.saturating_sub(1);
                        *cur
                    } else {
                        let init = qmd.v3_dependence_counter().saturating_sub(1);
                        if init > 0 {
                            self.pending_qmds.insert(qmd_va, init);
                        }
                        init
                    };
                    if rem == 0 {
                        self.pending_qmds.remove(&qmd_va);
                        true
                    } else {
                        false
                    }
                }
                // INCREMENT_DEPENDENCE
                0xC => {
                    let entry = self
                        .pending_qmds
                        .entry(qmd_va)
                        .or_insert_with(|| qmd.v3_dependence_counter());
                    *entry = entry.saturating_add(1);
                    false
                }
                _ => false,
            };

            if gpu_trace {
                static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
                    let cur_pending = self.pending_qmds.get(&qmd_va).copied();
                    eprintln!(
                        "[qmd-v3] va={qmd_va:#x} act={act:#x} qmd_dep={} pending={cur_pending:?} exec={should_execute} prog={:#x} grid=({},{},{}) dep0=({},{:#x},{})",
                        qmd.v3_dependence_counter(),
                        qmd.v3_program_address(),
                        qmd.v3_cta_raster_width(),
                        qmd.v3_cta_raster_height(),
                        qmd.v3_cta_raster_depth(),
                        qmd.v3_dependent_qmd0_enable(),
                        u64::from(qmd.v3_dependent_qmd0_pointer()) << 8,
                        qmd.v3_dependent_qmd0_action(),
                    );
                }
            }

            if !should_execute {
                continue;
            }

            let indirect_va = root_indirect_grid_va.take();
            self.dispatch_single_qmd_v3(qmd, indirect_va, deps);

            if qmd.v3_dependent_qmd0_enable() && qmd.v3_dependent_qmd0_pointer() != 0 {
                let dep_va = u64::from(qmd.v3_dependent_qmd0_pointer()) << 8;
                let dep_act = match qmd.v3_dependent_qmd0_action() {
                    1 => Some(2), // QMD_SCHEDULE
                    3 => Some(3), // QMD_INVALIDATE_COPY_SCHEDULE
                    4 => Some(7), // QMD_DECREMENT_DEPENDENCE
                    _ => None,
                };
                if let Some(next_act) = dep_act {
                    queue.push_back((dep_va, next_act));
                }
            }
        }
    }

    /// Invalidates all ways of the compute SSBO descriptor snapshot cache.
    #[inline]
    fn clear_sb_snap_ways(&mut self) {
        for set in &mut *self.sb_snap_table {
            for w in set {
                w.program = None;
                w.stamp = SbSnapStamp::EMPTY;
                w.valid_mask = 0;
                w.has_dup_slot = false;
                w.has_wide_slot = false;
                for s in &mut w.slots {
                    s.resolved_cache_gen = u64::MAX;
                    s.resolved_multi = None;
                }
            }
        }
    }

    /// Binds one already-decoded compute storage buffer slot (`sb_va`, `chosen_size`,
    /// `explicit_raw_sz`), bypassing pool lookup / PTE walk when `s.resolved_cache_gen`
    /// matches `*cp_ssbo_cache_buf_gen` and otherwise refreshing `s`'s cached
    /// physical span in place (returning `true` when `s` was updated).
    ///
    /// Takes disjoint field borrows so callers can pass
    /// `&mut self.sb_snap_table[set][way].slots[i]` directly with zero
    /// `SbSnapSlot::clone()` / `Arc<MultiRange>` refcount traffic.
    #[allow(clippy::too_many_arguments)]
    fn bind_resolved_compute_sb_slot_parts(
        cp_ssbo_cache_buf_gen: &mut u64,
        cp_ssbo_slot_cache: &mut [(u64, u64, u64, BufferUsageFlags); TOTAL_CP_STORAGE_BUFFERS],
        cp_ssbo_slot_size: &mut [u64; TOTAL_CP_STORAGE_BUFFERS],
        cp_sb_noncontig: &mut [NonContigSbEntry; CP_SB_NONCONTIG_SLOTS],
        cp_sb_va_cache: &mut [[CpSbVaEntry; 2]; CP_SB_VA_CACHE_SETS],
        diag: &mut DispatchDiag,
        deps: &mut StateUpdaterDeps<'_, R>,
        capabilities: &ryujinx_graphics_gal::Capabilities,
        slot: usize,
        s: &mut SbSnapSlot,
        flags: BufferUsageFlags,
        sb_alignment: u64,
        remap_gen: u64,
        cur_frame: u64,
    ) -> bool
    where
        R: 'static,
        R::Program: 'static,
    {
        let chosen_size = u64::from(s.chosen_size);
        let explicit_raw_sz = u64::from(s.explicit_raw_sz);
        let slot_key = (s.sb_va, explicit_raw_sz, remap_gen, flags);
        if s.resolved_cache_gen == *cp_ssbo_cache_buf_gen && s.sb_va != 0 && chosen_size > 0 {
            if s.resolved_pa != PTE_UNMAPPED && s.resolved_aligned_size != 0 {
                let aligned_size = u64::from(s.resolved_aligned_size);
                diag.sb_pool_hits += 1;
                deps.buffer_manager.touch_compute_sb_pool_slot(
                    slot,
                    s.resolved_pool_cslot,
                    s.resolved_pa,
                    aligned_size,
                    *cp_ssbo_cache_buf_gen,
                    cur_frame,
                );
                deps.buffer_manager.set_compute_storage_buffer_resolved(
                    capabilities,
                    slot,
                    s.sb_va,
                    chosen_size,
                    s.resolved_pa,
                    aligned_size,
                    flags,
                    remap_gen,
                    *cp_ssbo_cache_buf_gen,
                );
                if slot < TOTAL_CP_STORAGE_BUFFERS {
                    cp_ssbo_slot_cache[slot] = slot_key;
                    cp_ssbo_slot_size[slot] = chosen_size;
                }
                return false;
            }
            if let Some(ref arc_range) = s.resolved_multi {
                diag.sb_pool_hits += 1;
                deps.buffer_manager
                    .set_compute_storage_buffer_multi_resolved(
                        capabilities,
                        slot,
                        s.sb_va,
                        chosen_size,
                        arc_range,
                        flags,
                        remap_gen,
                        *cp_ssbo_cache_buf_gen,
                    );
                if slot < TOTAL_CP_STORAGE_BUFFERS {
                    cp_ssbo_slot_cache[slot] = slot_key;
                    cp_ssbo_slot_size[slot] = chosen_size;
                }
                return false;
            }
        }
        let is_nvn_16b = explicit_raw_sz != 0 && chosen_size == explicit_raw_sz;
        let nc_idx = cp_sb_noncontig_idx(s.sb_va, explicit_raw_sz);
        let known_noncontig = is_nvn_16b && s.sb_va != 0 && {
            let nc = cp_sb_noncontig[nc_idx];
            nc.va == s.sb_va
                && nc.size == explicit_raw_sz
                && nc.remap_gen == remap_gen
                && nc.buf_gen == *cp_ssbo_cache_buf_gen
                && nc.misses >= 2
        };
        if !known_noncontig && s.sb_va != 0 && chosen_size > 0 {
            if let Some((aligned_pa, aligned_size, _)) =
                deps.buffer_manager.try_lookup_compute_sb_pool_with_frame(
                    deps.memory_manager,
                    sb_alignment,
                    s.sb_va,
                    chosen_size,
                    remap_gen,
                    *cp_ssbo_cache_buf_gen,
                    cur_frame,
                )
            {
                diag.sb_pool_hits += 1;
                deps.buffer_manager.set_compute_storage_buffer_resolved(
                    capabilities,
                    slot,
                    s.sb_va,
                    chosen_size,
                    aligned_pa,
                    aligned_size,
                    flags,
                    remap_gen,
                    *cp_ssbo_cache_buf_gen,
                );
                if let Ok(aligned_sz_u32) = u32::try_from(aligned_size) {
                    s.resolved_pa = aligned_pa;
                    s.resolved_aligned_size = aligned_sz_u32;
                    s.resolved_cache_gen = *cp_ssbo_cache_buf_gen;
                    s.resolved_pool_cslot = deps.buffer_manager.cp_sb_last_hit_cache_slot();
                    s.resolved_multi = None;
                }
                if slot < TOTAL_CP_STORAGE_BUFFERS {
                    cp_ssbo_slot_cache[slot] = slot_key;
                    cp_ssbo_slot_size[slot] = chosen_size;
                }
                return true;
            }
        }
        if is_nvn_16b && s.sb_va != 0 {
            let expected_aligned = explicit_raw_sz
                .checked_add(s.sb_va & (sb_alignment - 1))
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            if let Some(cached) = lookup_cp_sb_va_cache(
                cp_sb_va_cache,
                s.sb_va,
                explicit_raw_sz,
                expected_aligned,
                remap_gen,
                *cp_ssbo_cache_buf_gen,
            ) {
                if cached.resolved_pa != PTE_UNMAPPED && cached.resolved_aligned_size != 0 {
                    let aligned_size = u64::from(cached.resolved_aligned_size);
                    diag.sb_pool_hits += 1;
                    deps.buffer_manager.touch_compute_sb_pool_slot(
                        slot,
                        cached.resolved_pool_cslot,
                        cached.resolved_pa,
                        aligned_size,
                        *cp_ssbo_cache_buf_gen,
                        cur_frame,
                    );
                    deps.buffer_manager.set_compute_storage_buffer_resolved(
                        capabilities,
                        slot,
                        s.sb_va,
                        chosen_size,
                        cached.resolved_pa,
                        aligned_size,
                        flags,
                        remap_gen,
                        *cp_ssbo_cache_buf_gen,
                    );
                    s.resolved_pa = cached.resolved_pa;
                    s.resolved_aligned_size = cached.resolved_aligned_size;
                    s.resolved_cache_gen = *cp_ssbo_cache_buf_gen;
                    s.resolved_pool_cslot = cached.resolved_pool_cslot;
                    s.resolved_multi = None;
                    if slot < TOTAL_CP_STORAGE_BUFFERS {
                        cp_ssbo_slot_cache[slot] = slot_key;
                        cp_ssbo_slot_size[slot] = chosen_size;
                    }
                    return true;
                }
                if let Some(ref arc_range) = cached.resolved_multi {
                    diag.sb_pool_hits += 1;
                    deps.buffer_manager
                        .set_compute_storage_buffer_multi_resolved(
                            capabilities,
                            slot,
                            s.sb_va,
                            chosen_size,
                            arc_range,
                            flags,
                            remap_gen,
                            *cp_ssbo_cache_buf_gen,
                        );
                    s.resolved_pa = PTE_UNMAPPED;
                    s.resolved_aligned_size = 0;
                    s.resolved_cache_gen = *cp_ssbo_cache_buf_gen;
                    s.resolved_pool_cslot = u16::MAX;
                    s.resolved_multi = Some(Arc::clone(arc_range));
                    if slot < TOTAL_CP_STORAGE_BUFFERS {
                        cp_ssbo_slot_cache[slot] = slot_key;
                        cp_ssbo_slot_size[slot] = chosen_size;
                    }
                    return true;
                }
            }
        }
        if is_nvn_16b {
            diag.sb_slow_16b += 1;
        } else {
            diag.sb_slow_raw += 1;
        }
        let is_multi_range = deps.buffer_manager.set_compute_storage_buffer(
            deps.buffer_cache,
            deps.memory_manager,
            capabilities,
            slot,
            s.sb_va,
            chosen_size,
            flags,
        );
        let post_buf_gen = deps.buffer_cache.removal_generation();
        if post_buf_gen != *cp_ssbo_cache_buf_gen {
            *cp_ssbo_slot_cache = [CP_SSBO_SLOT_EMPTY; TOTAL_CP_STORAGE_BUFFERS];
            *cp_ssbo_slot_size = [0; TOTAL_CP_STORAGE_BUFFERS];
            *cp_ssbo_cache_buf_gen = post_buf_gen;
        }
        let (r_pa, r_sz, r_cslot, r_multi) = deps
            .buffer_manager
            .capture_compute_sb_resolved(slot, post_buf_gen);
        if is_nvn_16b && s.sb_va != 0 {
            insert_cp_sb_va_cache(
                cp_sb_va_cache,
                s.sb_va,
                explicit_raw_sz,
                remap_gen,
                r_pa,
                r_sz,
                post_buf_gen,
                r_cslot,
                r_multi.clone(),
            );
        }
        s.resolved_pa = r_pa;
        s.resolved_aligned_size = r_sz;
        s.resolved_cache_gen = if r_pa != PTE_UNMAPPED || r_multi.is_some() {
            post_buf_gen
        } else {
            u64::MAX
        };
        s.resolved_pool_cslot = r_cslot;
        s.resolved_multi = r_multi;
        // Only record a buffer in `cp_sb_noncontig` when it is genuinely
        // non-contiguous (`range.count() > 1`), never when a contiguous buffer
        // merely missed/evicted from `cp_sb_pool`.
        if is_nvn_16b && is_multi_range && s.sb_va != 0 && !known_noncontig {
            let e = &mut cp_sb_noncontig[nc_idx];
            if e.va == s.sb_va
                && e.size == explicit_raw_sz
                && e.remap_gen == remap_gen
                && e.buf_gen == post_buf_gen
            {
                e.misses = e.misses.saturating_add(1).min(2);
            } else {
                *e = NonContigSbEntry {
                    va: s.sb_va,
                    size: explicit_raw_sz,
                    remap_gen,
                    buf_gen: post_buf_gen,
                    misses: 1,
                };
            }
        }
        if slot < TOTAL_CP_STORAGE_BUFFERS {
            cp_ssbo_slot_cache[slot] = slot_key;
            cp_ssbo_slot_size[slot] = chosen_size;
        }
        true
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn bind_resolved_compute_sb_slot(
        &mut self,
        deps: &mut StateUpdaterDeps<'_, R>,
        capabilities: &ryujinx_graphics_gal::Capabilities,
        slot: usize,
        s: &mut SbSnapSlot,
        flags: BufferUsageFlags,
        sb_alignment: u64,
        remap_gen: u64,
        cur_frame: u64,
    ) -> bool
    where
        R: 'static,
        R::Program: 'static,
    {
        Self::bind_resolved_compute_sb_slot_parts(
            &mut self.cp_ssbo_cache_buf_gen,
            &mut self.cp_ssbo_slot_cache,
            &mut self.cp_ssbo_slot_size,
            &mut self.cp_sb_noncontig,
            &mut self.cp_sb_va_cache,
            &mut self.diag,
            deps,
            capabilities,
            slot,
            s,
            flags,
            sb_alignment,
            remap_gen,
            cur_frame,
        )
    }

    /// Invalidates channel-local compute texture/pool caches whenever a
    /// channel switch or `rebind` bumped
    /// [`crate::memory::BufferManager::rebind_generation`].
    ///
    /// Note that `BufferManager::rebind` and `rebind_compute` only force host
    /// pipeline re-emission on the next `commit_compute_bindings` without
    /// modifying `cp_uniform_buffers` or `cp_storage_buffers`, so UBO/SSBO
    /// slot shadows and `sb_snap_table` remain valid across channel switches
    /// unless the `BufferManager` instance itself changed.
    #[inline]
    fn sync_rebind_generation(&mut self, buffer_manager: &crate::memory::BufferManager) {
        let bm_ptr = std::ptr::from_ref(buffer_manager) as usize;
        if self.last_bm_ptr != bm_ptr {
            self.last_bm_ptr = bm_ptr;
            self.cp_ubo_slot_cache = [CP_UBO_SLOT_EMPTY; 8];
            self.cp_ubo_slot_buf_gen = [u64::MAX; 8];
            self.cp_ubo_slot_live = [const { None }; 8];
            self.cp_ssbo_slot_cache = [CP_SSBO_SLOT_EMPTY; TOTAL_CP_STORAGE_BUFFERS];
            self.cp_ssbo_slot_size = [0; TOTAL_CP_STORAGE_BUFFERS];
            self.cp_ssbo_cache_buf_gen = u64::MAX;
            for set in &mut *self.cp_sb_va_cache {
                set[0] = CpSbVaEntry::EMPTY;
                set[1] = CpSbVaEntry::EMPTY;
            }
            self.last_bda_sync_key = None;
            self.last_bda_writes_raw = false;
            self.cp_known_shaders.clear();
            self.clear_sb_snap_ways();
        }
        let rebind_gen = buffer_manager.rebind_generation();
        if self.last_cp_rebind_gen != rebind_gen {
            self.last_cp_rebind_gen = rebind_gen;
            self.last_cp_sampler_pool = None;
            self.last_cp_texture_pool = None;
            self.last_cp_tbi = None;
            self.last_cp_tex_program = None;
            self.last_cp_tex_cb_mask = u32::MAX;
            self.last_cp_img_cb_mask = u32::MAX;
        }
        let channel_rebind_gen = buffer_manager.channel_rebind_generation();
        if self.last_channel_rebind_gen != channel_rebind_gen {
            self.last_channel_rebind_gen = channel_rebind_gen;
            self.bda_l1_needs_rebind = true;
        }
    }

    /// Returns whether `shader_gpu_va` has at least 8 mapped bytes, caching the
    /// last verified `(shader_gpu_va, remap_gen)` across repeat dispatches.
    #[inline]
    fn is_shader_va_mapped(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        shader_gpu_va: u64,
    ) -> bool {
        if shader_gpu_va == 0 {
            return false;
        }
        let remap_gen = memory_manager.remap_generation();
        if self.last_valid_shader_va == (shader_gpu_va, remap_gen) {
            return true;
        }
        if memory_manager.get_mapped_size(shader_gpu_va, 8) > 0 {
            self.last_valid_shader_va = (shader_gpu_va, remap_gen);
            true
        } else {
            false
        }
    }

    /// Writes a `QMDv3` completion semaphore using [`Self::last_rel_pages`] (with
    /// sub-page 256-byte overlap caching) and [`Self::last_rel_bufs`] to bypass
    /// global `MemoryTracking` locks whenever the semaphore either avoids GPU
    /// buffers entirely or lies strictly inside a single cached physical buffer.
    fn release_qmd_v3_semaphore_cached(
        &mut self,
        deps: &StateUpdaterDeps<'_, R>,
        rel: super::compute_qmd::QmdV3Release,
    ) {
        if let Some(sp_id) = crate::synchronization::try_decode_syncpt_shim(rel.address) {
            if self.has_pending_writable_dispatch {
                deps.context.create_host_sync_if_needed(
                    semaphore_updater::syncpoint_sync_flags_for_frame(deps.context.frame_number()),
                );
                self.has_pending_writable_dispatch = false;
            }
            deps.guest_writes
                .increment_syncpoint(deps.context.synchronization(), sp_id);
            return;
        }
        if rel.address == 0 {
            return;
        }
        let page_va = rel.address & !0xFFF;
        let page_off = rel.address & 0xFFF;
        let remap_gen = deps.memory_manager.remap_generation();
        let removal_gen = deps.buffer_cache.removal_generation();
        let struct_gen = deps.buffer_cache.structure_generation();
        let (entry, missed) = lookup_or_cache_page(
            &mut self.last_rel_pages,
            page_va,
            remap_gen,
            removal_gen,
            struct_gen,
            deps.memory_manager,
            deps.buffer_cache,
        );
        let page_pa = entry.page_pa;
        if missed && page_pa != PTE_UNMAPPED {
            deps.memory_manager.mark_report_page(rel.address);
        }
        if page_pa == PTE_UNMAPPED {
            return;
        }
        let rel_len = qmd_v3_release_len(rel);
        let straddles_page = page_off + rel_len > 0x1000;
        let rel_pa = page_pa + page_off;
        let rel_end = rel_pa.saturating_add(rel_len);
        let page_overlaps_buf = entry.overlaps_buf;
        let single_buf_overlap = page_overlaps_buf
            && !straddles_page
            && rel_pa >= entry.ov_buf_start
            && rel_end <= entry.ov_buf_end;
        let overlaps_buf = if !page_overlaps_buf {
            false
        } else if single_buf_overlap || straddles_page {
            true
        } else if (page_off & 0xFF) + rel_len <= 256 {
            let sub_bit = 1u16 << ((page_off >> 8) as u32);
            if (entry.checked_256_mask & sub_bit) != 0 {
                (entry.overlap_256_mask & sub_bit) != 0
            } else {
                let slot_pa = page_pa + (page_off & !0xFF);
                let ov = deps.buffer_cache.has_physical_buffer_overlap(slot_pa, 256);
                entry.checked_256_mask |= sub_bit;
                if ov {
                    entry.overlap_256_mask |= sub_bit;
                }
                ov
            }
        } else {
            deps.buffer_cache
                .has_physical_buffer_overlap(rel_pa, rel_len)
        };
        let page_overlaps_tex = if single_buf_overlap {
            let tex_gen = deps.texture_cache.generation_for_64m_bucket(page_pa);
            if entry.tex_struct_gen != tex_gen {
                entry.overlaps_tex = deps.texture_cache.has_overlap_range(page_pa, 0x1000);
                entry.tex_struct_gen = tex_gen;
            }
            entry.overlaps_tex
        } else {
            false
        };
        let cmp = deps.texture_manager.compute();
        let gfx = deps.texture_manager.graphics();
        let cur_pool_key = [
            (cmp.texture_pool_gpu_va(), cmp.texture_pool_maximum_id()),
            (cmp.sampler_pool_gpu_va(), cmp.sampler_pool_maximum_id()),
            (gfx.texture_pool_gpu_va(), gfx.texture_pool_maximum_id()),
            (gfx.sampler_pool_gpu_va(), gfx.sampler_pool_maximum_id()),
        ];
        if entry.pool_key != cur_pool_key {
            entry.page_in_pool = cur_pool_key
                .iter()
                .any(|&(base, max_id)| page_in_descriptor_pool(page_va, base, max_id));
            entry.pool_key = cur_pool_key;
        }
        let in_pool = entry.page_in_pool
            && cur_pool_key
                .iter()
                .any(|&(base, max_id)| addr_in_descriptor_pool(rel.address, base, max_id));
        if self.has_pending_writable_dispatch && deps.context.has_pending_readback_sync() {
            const STALL_URGENCY_FRAME_WINDOW: u64 = 4;
            let cur_frame = deps.context.frame_number();
            let compute_stall_urgent = crate::memory::buffer::had_recent_compute_readback_stall(
                cur_frame,
                STALL_URGENCY_FRAME_WINDOW,
            );
            if !overlaps_buf || compute_stall_urgent {
                self.maybe_sync_readback_on_release(deps.context, compute_stall_urgent);
            }
        }
        let write_mode = if !straddles_page && !in_pool {
            if !overlaps_buf {
                QmdV3ReleaseWriteMode::UntrackedPa(rel_pa)
            } else if single_buf_overlap
                && (!page_overlaps_tex || !deps.texture_cache.has_overlap_range(rel_pa, rel_len))
            {
                lookup_qmd_buf(
                    &mut self.last_rel_bufs,
                    deps.buffer_cache,
                    removal_gen,
                    rel_pa,
                    rel_end,
                )
                .map_or(QmdV3ReleaseWriteMode::Tracked, |buf| {
                    QmdV3ReleaseWriteMode::SingleBufPa(rel_pa, buf)
                })
            } else {
                QmdV3ReleaseWriteMode::Tracked
            }
        } else {
            QmdV3ReleaseWriteMode::Tracked
        };
        release_qmd_v3_semaphore_write(
            deps.context,
            deps.memory_manager,
            deps.guest_writes,
            rel,
            write_mode,
            Some(&mut self.last_rel_dirty_spans),
        );
    }

    /// Returns the cached linear DRAM backing `(base_ptr, size)` and
    /// `cpu_remap_generation()` for `memory_manager`, refreshing backing info
    /// only when `(mm_id, cpu_remap_gen)` changes and avoiding repeat virtual
    /// `memory_manager.physical().cpu_remap_generation()` calls per dispatch.
    #[inline]
    fn backing_host_and_remap(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        physical_memory: &crate::memory::PhysicalMemory,
    ) -> (Option<(usize, usize)>, u64) {
        let cpu_remap_gen = physical_memory.cpu_remap_generation();
        let mm_id = memory_manager.id();
        if cpu_remap_gen == 0 {
            self.cached_backing_cpu_remap_gen = 0;
            if self.cached_backing_mm_id != mm_id {
                self.cached_backing_mm_id = mm_id;
                self.cached_backing_host = memory_manager
                    .physical()
                    .backing_host_info()
                    .filter(|&(base, size)| base != 0 && size >= COMPUTE_CBUF_PAGE_SIZE as usize);
            }
            return (self.cached_backing_host, 0);
        }
        if self.cached_backing_mm_id != mm_id || self.cached_backing_cpu_remap_gen != cpu_remap_gen
        {
            self.cached_backing_mm_id = mm_id;
            self.cached_backing_cpu_remap_gen = cpu_remap_gen;
            self.cached_backing_host = memory_manager
                .physical()
                .backing_host_info()
                .filter(|&(base, size)| base != 0 && size >= COMPUTE_CBUF_PAGE_SIZE as usize);
        }
        (self.cached_backing_host, cpu_remap_gen)
    }

    /// Binds (or unbinds if invalid in `qmd_cb_valid`) only the `QMDv3` constant
    /// buffer slots set in `slot_mask` (`0..8`), keeping `cp_ubo_bound_mask` and
    /// `cp_ubo_slot_cache` in exact sync with `BufferManager`.
    ///
    /// When `BufferCache::removal_generation` advances, lazily revalidates
    /// touched `cp_ubo_slot_cache` entries against their live physical
    /// [`crate::memory::Buffer`] handles (`!is_disposed() && fully_contains`)
    /// instead of wiping all 8 slots on any unrelated `BufferCache` removal.
    fn bind_qmd_v3_cb_mask(
        &mut self,
        deps: &mut StateUpdaterDeps<'_, R>,
        qmd_cb_va: &[u64; 8],
        qmd_cb_sz: &[u64; 8],
        qmd_cb_valid: u8,
        slot_mask: u8,
        cb_remap_gen: u64,
    ) {
        if slot_mask == 0 {
            return;
        }
        let mut cur_buf_gen = deps.buffer_cache.removal_generation();
        let cur_frame = deps.buffer_cache.frame_number();
        let mut ubo_epoch: Option<u64> = None;
        let mut rem = slot_mask;
        while rem != 0 {
            let index = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let bit = 1u32 << index;
            if (qmd_cb_valid & (1u8 << index)) != 0 {
                let va = qmd_cb_va[index];
                let sz = qmd_cb_sz[index];
                self.cp_ubo_bound_mask |= bit;
                let key = (va, sz, cb_remap_gen);
                if self.cp_ubo_slot_cache[index] == key {
                    if self.cp_ubo_slot_buf_gen[index] == cur_buf_gen {
                        self.diag.cb_slot_hits += 1;
                        continue;
                    }
                    let revalidated = if va == 0 || sz == 0 {
                        true
                    } else if let Some((pa, cached_sz, ref weak_buf)) = self.cp_ubo_slot_live[index]
                    {
                        cached_sz == sz
                            && weak_buf.upgrade().is_some_and(|buf| {
                                if !buf.is_disposed() && buf.fully_contains(pa, sz) {
                                    buf.touch_used_frame(cur_frame);
                                    true
                                } else {
                                    false
                                }
                            })
                    } else {
                        false
                    };
                    if revalidated {
                        self.cp_ubo_slot_buf_gen[index] = cur_buf_gen;
                        self.diag.cb_slot_hits += 1;
                        continue;
                    }
                }
                self.diag.cb_slot_sets += 1;
                let cur_ubo_epoch = ubo_epoch.unwrap_or_else(|| {
                    deps.buffer_manager
                        .resolve_ubo_epoch(deps.memory_manager, cb_remap_gen)
                });
                let (post_gen, post_ubo_epoch) =
                    deps.buffer_manager.set_compute_uniform_buffer_with_gens(
                        deps.buffer_cache,
                        deps.memory_manager,
                        index,
                        va,
                        sz,
                        cb_remap_gen,
                        cur_buf_gen,
                        cur_ubo_epoch,
                    );
                cur_buf_gen = post_gen;
                ubo_epoch = Some(post_ubo_epoch);
                self.cp_ubo_slot_cache[index] = key;
                self.cp_ubo_slot_buf_gen[index] = post_gen;
                self.cp_ubo_slot_live[index] = if va != 0 && sz != 0 {
                    let bounds = deps
                        .buffer_manager
                        .get_uniform_buffer_bounds(true, 0, index);
                    if bounds.range.count() == 1 {
                        let sub = bounds.range.get_sub_range(0);
                        let pa = sub.address();
                        if pa != PTE_UNMAPPED && sub.size() == sz {
                            deps.buffer_cache
                                .find_buffer_arc(pa, sz)
                                .filter(|b| b.fully_contains(pa, sz))
                                .map(|b| (pa, sz, Arc::downgrade(&b)))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
            } else if (self.cp_ubo_bound_mask & bit) != 0 {
                self.cp_ubo_bound_mask &= !bit;
                self.diag.cb_slot_sets += 1;
                let cur_ubo_epoch = ubo_epoch.unwrap_or_else(|| {
                    deps.buffer_manager
                        .resolve_ubo_epoch(deps.memory_manager, cb_remap_gen)
                });
                let (post_gen, post_ubo_epoch) =
                    deps.buffer_manager.set_compute_uniform_buffer_with_gens(
                        deps.buffer_cache,
                        deps.memory_manager,
                        index,
                        0,
                        0,
                        cb_remap_gen,
                        cur_buf_gen,
                        cur_ubo_epoch,
                    );
                cur_buf_gen = post_gen;
                ubo_epoch = Some(post_ubo_epoch);
                self.cp_ubo_slot_cache[index] = (0, 0, cb_remap_gen);
                self.cp_ubo_slot_buf_gen[index] = post_gen;
                self.cp_ubo_slot_live[index] = None;
            }
        }
    }

    /// Checks whether `shader_gpu_va` has a code-verified cached `QMDv3` variant
    /// matching `(pool_state, compute_state, qmd_cb_use_mask)`, returning its
    /// `(tex_cb_mask, img_cb_mask, used_cb_mask)` so unused CB slots can be skipped.
    fn try_match_known_qmd_v3_shader(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        shader_gpu_va: u64,
        pool_state: &GpuChannelPoolState,
        compute_state: &GpuChannelComputeState,
        texture_buffer_index: i32,
        qmd_cb_use_mask: u32,
        cb_remap_gen: u64,
    ) -> Option<(u32, u32, u8)> {
        if crate::shader::ShaderCache::<R>::is_dumping_glsl() {
            return None;
        }
        let mm_id = memory_manager.id();
        let entry = self.cp_known_shaders.get_mut(&shader_gpu_va)?;
        if entry.mm_id != mm_id || entry.remap_gen != cb_remap_gen || entry.code_handles.is_empty()
        {
            return None;
        }
        let cur_untracked = memory_manager.physical().untracked_write_generation();
        if entry.untracked_writes != cur_untracked
            || entry
                .code_handles
                .iter()
                .any(|h| h.dirty() || h.is_volatile())
        {
            for h in &entry.code_handles {
                h.reprotect(false);
            }
            entry.untracked_writes = cur_untracked;
            entry.variants.clear();
            return None;
        }
        for h in &entry.code_handles {
            h.note_clean_check();
        }
        let cb_mask_provider = |_is_compute: bool, _stage: usize| qmd_cb_use_mask;
        for variant in &mut entry.variants {
            let Some(prog) = variant.program.upgrade() else {
                continue;
            };
            let code_len = prog
                .shaders
                .first()
                .and_then(Option::as_ref)
                .and_then(|s| s.code.as_ref())
                .map_or(0, |c| c.len() as u64);
            if code_len == 0 || code_len > entry.code_size {
                continue;
            }
            if prog.specialization_state.matches_compute(
                pool_state,
                compute_state,
                true,
                &cb_mask_provider,
            ) {
                if variant.tbi != texture_buffer_index {
                    let (tex_mask, img_mask) =
                        compute_tex_and_img_cb_slot_masks(&prog, texture_buffer_index);
                    let extra_mask =
                        compute_extra_tex_and_img_cb_slot_mask(&prog, texture_buffer_index);
                    variant.tbi = texture_buffer_index;
                    variant.tex_cb_mask = tex_mask;
                    variant.img_cb_mask = img_mask;
                    variant.used_cb_mask = compute_qmd_v3_used_cb_mask(
                        &prog,
                        union_cb_slot_mask(tex_mask, extra_mask),
                        img_mask,
                    );
                }
                return Some((
                    variant.tex_cb_mask,
                    variant.img_cb_mask,
                    variant.used_cb_mask,
                ));
            }
        }
        None
    }

    /// Records a `QMDv3` compute shader variant into `cp_known_shaders` and
    /// attaches write-tracking handles once the shader VA becomes hot, returning
    /// its precomputed `(tex_cb_mask, img_cb_mask)`.
    fn record_known_qmd_v3_shader(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        code_accessor: &ShaderCodeAccessor<'_>,
        shader_gpu_va: u64,
        cs: &Arc<CachedShaderProgram>,
        texture_buffer_index: i32,
        cb_remap_gen: u64,
    ) -> (u32, u32) {
        let (tex_cb_mask, img_cb_mask) =
            compute_tex_and_img_cb_slot_masks(cs, texture_buffer_index);
        let extra_cb_mask = compute_extra_tex_and_img_cb_slot_mask(cs, texture_buffer_index);
        let used_cb_mask = compute_qmd_v3_used_cb_mask(
            cs,
            union_cb_slot_mask(tex_cb_mask, extra_cb_mask),
            img_cb_mask,
        );
        let cs_code_len = cs
            .shaders
            .first()
            .and_then(Option::as_ref)
            .and_then(|s| s.code.as_deref())
            .map_or(0, |c| c.len() as u64);
        let mm_id = memory_manager.id();
        let entry = self
            .cp_known_shaders
            .entry(shader_gpu_va)
            .or_insert_with(|| CpKnownShader {
                mm_id,
                remap_gen: cb_remap_gen,
                code_size: 0,
                untracked_writes: 0,
                code_handles: Vec::new(),
                lookups: 0,
                variants: Vec::new(),
            });
        if entry.mm_id != mm_id || entry.remap_gen != cb_remap_gen {
            entry.mm_id = mm_id;
            entry.remap_gen = cb_remap_gen;
            entry.code_size = 0;
            entry.code_handles.clear();
            entry.lookups = 0;
            entry.variants.clear();
        } else if cs_code_len > entry.code_size {
            entry.code_size = cs_code_len;
            entry.code_handles.clear();
            entry.lookups = 0;
        }
        if entry.code_size == 0 {
            entry.code_size = cs_code_len;
        }
        let cs_ptr = Arc::as_ptr(cs);
        let existing = entry
            .variants
            .iter_mut()
            .find(|v| v.program.strong_count() > 0 && std::ptr::eq(v.program.as_ptr(), cs_ptr));
        if let Some(v) = existing {
            v.tbi = texture_buffer_index;
            v.tex_cb_mask = tex_cb_mask;
            v.img_cb_mask = img_cb_mask;
            v.used_cb_mask = used_cb_mask;
        } else {
            entry.variants.retain(|v| v.program.strong_count() > 0);
            if entry.variants.len() < CP_KNOWN_SHADER_MAX_VARIANTS {
                entry.variants.push(CpKnownVariant {
                    program: Arc::downgrade(cs),
                    tbi: texture_buffer_index,
                    tex_cb_mask,
                    img_cb_mask,
                    used_cb_mask,
                });
            }
        }
        if entry.code_handles.is_empty() && entry.code_size > 0 {
            entry.lookups = entry.lookups.saturating_add(1);
            if entry.lookups >= CP_KNOWN_SHADER_WATCH_THRESHOLD {
                let range = memory_manager.get_physical_regions(shader_gpu_va, entry.code_size);
                let mut handles = Vec::with_capacity(range.count());
                let mut ok = range.count() > 0;
                for i in 0..range.count() {
                    let sub = range.get_sub_range(i);
                    if sub.address() == PTE_UNMAPPED {
                        ok = false;
                        break;
                    }
                    if let Some(h) = memory_manager
                        .physical()
                        .begin_code_tracking(sub.address(), sub.size())
                    {
                        handles.push(h);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let untracked = memory_manager.physical().untracked_write_generation();
                    // One-time post-arm code verification eliminates any TOCTOU
                    // window between `get_compute_shader` and `begin_code_tracking`
                    // and drops any prior variant whose code was overwritten.
                    entry.variants.retain(|v| {
                        v.program.upgrade().is_some_and(|prog| {
                            prog.shaders
                                .first()
                                .and_then(Option::as_ref)
                                .and_then(|s| s.code.as_deref())
                                .is_some_and(|code| {
                                    use crate::shader::hash_table::DataAccessor as _;
                                    code_accessor.get_span(0, code.len()).as_ref() == code
                                })
                        })
                    });
                    if !entry.variants.is_empty() {
                        entry.untracked_writes = untracked;
                        entry.code_handles = handles;
                    }
                }
                entry.lookups = 0;
            }
        }
        (tex_cb_mask, img_cb_mask)
    }

    /// Executes a single Ampere `NVC7C0_QMDV03_00` descriptor: optional compute
    /// shader dispatch followed by Release0/Release1/Release2 semaphores.
    fn dispatch_single_qmd_v3(
        &mut self,
        qmd: &ComputeQmd,
        indirect_grid_gpu_va: Option<u64>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) where
        R: 'static,
        R::Program: 'static,
    {
        use core::mem::offset_of;
        deps.context.note_guest_barrier(GuestBarrier::Compute);
        self.sync_rebind_generation(deps.buffer_manager);
        let shader_gpu_va = qmd.v3_program_address();
        let mut grid_w = qmd.v3_cta_raster_width();
        let mut grid_h = qmd.v3_cta_raster_height();
        let mut grid_d = qmd.v3_cta_raster_depth();

        static QMD3_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *QMD3_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some()) {
            eprintln!(
                "[compute-qmd3] shader={shader_gpu_va:#x} grid=({grid_w},{grid_h},{grid_d}) ind={indirect_grid_gpu_va:?} rel0={:?} rel1={:?} rel2={:?}",
                qmd.v3_release(0).map(|r| (r.address, r.payload_lo)),
                qmd.v3_release(1).map(|r| (r.address, r.payload_lo)),
                qmd.v3_release(2).map(|r| (r.address, r.payload_lo)),
            );
        }

        self.diag.start();
        if invalidates_shader_data_cache(qmd) {
            self.invalidate_shader_data_cache();
        }
        let has_valid_indirect = indirect_grid_gpu_va.is_some()
            && shader_gpu_va != 0
            && deps.memory_manager.get_mapped_size(shader_gpu_va, 16) >= 16
            && {
                let mut hdr = [0u8; 16];
                deps.memory_manager
                    .read_bytes_into(shader_gpu_va, &mut hdr, false);
                hdr.iter().any(|&b| b != 0)
            };
        if (has_valid_indirect || (grid_w > 0 && grid_h > 0 && grid_d > 0))
            && self.is_shader_va_mapped(deps.memory_manager, shader_gpu_va)
        {
            self.diag.dispatches += 1;
            let capabilities = deps.context.capabilities();
            let local_memory_size = qmd
                .v3_shader_local_memory_low_size()
                .saturating_add(qmd.v3_shader_local_memory_high_size());
            let raw_shared_memory_size = qmd.v3_shared_memory_size();
            let shared_memory_size = if raw_shared_memory_size
                > capabilities.maximum_compute_shared_memory_size
                && capabilities.supports_buffer_device_address
            {
                raw_shared_memory_size.min(128 * 1024)
            } else {
                raw_shared_memory_size.min(capabilities.maximum_compute_shared_memory_size)
            };

            // QMDv3 defines 8 hardware constant buffer slots (`0..8`, words[32..48]);
            // indices `>= 8` are not present in QMDv3 and must be cleared cleanly.
            // Extract the 8 slot descriptors up front so verified known shaders can
            // resolve first and bind only the CB slots they actually reference.
            let cb_remap_gen = deps.memory_manager.remap_generation();
            let mut qmd_cb_valid = 0u8;
            let mut qmd_cb_va = [0u64; 8];
            let mut qmd_cb_sz = [0u64; 8];
            let mut qmd_cb_use_mask = 0u32;
            for index in 0..8 {
                if qmd.v3_constant_buffer_valid(index) {
                    let va = qmd.v3_constant_buffer_addr(index);
                    let sz = qmd.v3_constant_buffer_size(index);
                    qmd_cb_valid |= 1u8 << index;
                    qmd_cb_va[index] = va;
                    qmd_cb_sz[index] = sz;
                    if va != 0 && sz != 0 {
                        qmd_cb_use_mask |= 1u32 << index;
                    }
                }
            }
            if (self.cp_ubo_bound_mask & !0xFF) != 0 {
                for index in 8..TOTAL_CP_UNIFORM_BUFFERS {
                    let bit = 1u32 << index;
                    if (self.cp_ubo_bound_mask & bit) != 0 {
                        self.cp_ubo_bound_mask &= !bit;
                        self.diag.cb_slot_sets += 1;
                        deps.buffer_manager.set_compute_uniform_buffer(
                            deps.buffer_cache,
                            deps.memory_manager,
                            index,
                            0,
                            0,
                        );
                    }
                }
            }

            let read_u32 = |off: usize| self.state.field::<u32>(off);
            let sampler_pool_gpu_va = (u64::from(
                read_u32(offset_of!(ComputeClassState, set_tex_sampler_pool_a)) & 0x1_FFFF,
            ) << 32)
                | u64::from(read_u32(offset_of!(
                    ComputeClassState,
                    set_tex_sampler_pool_b
                )));
            let texture_pool_gpu_va = (u64::from(
                read_u32(offset_of!(ComputeClassState, set_tex_header_pool_a)) & 0x1_FFFF,
            ) << 32)
                | u64::from(read_u32(offset_of!(
                    ComputeClassState,
                    set_tex_header_pool_b
                )));
            let sampler_pool_maximum_id =
                (read_u32(offset_of!(ComputeClassState, set_tex_sampler_pool_c)) & 0xF_FFFF) as i32;
            let texture_pool_maximum_id =
                (read_u32(offset_of!(ComputeClassState, set_tex_header_pool_c)) & 0x3F_FFFF) as i32;
            let raw_tbi =
                (read_u32(offset_of!(ComputeClassState, set_bindless_texture)) & 0x7) as i32;
            let texture_buffer_index = if raw_tbi == 0 { 2 } else { raw_tbi };

            let pool_state = GpuChannelPoolState::new(
                texture_pool_gpu_va,
                texture_pool_maximum_id,
                texture_buffer_index,
            );
            let mut compute_state = GpuChannelComputeState::new(
                qmd.v3_cta_thread_dimension0().max(1),
                qmd.v3_cta_thread_dimension1().max(1),
                qmd.v3_cta_thread_dimension2().max(1),
                local_memory_size,
                shared_memory_size,
                deps.buffer_manager.has_unaligned_storage_buffers(),
            );

            let code_accessor = ShaderCodeAccessor::new_lazy(deps.memory_manager, shader_gpu_va);
            let known_hit = self.try_match_known_qmd_v3_shader(
                deps.memory_manager,
                shader_gpu_va,
                &pool_state,
                &compute_state,
                texture_buffer_index,
                qmd_cb_use_mask,
                cb_remap_gen,
            );
            let (mut cs, mut precomputed_cb_masks, did_eager_cb_bind) =
                if let Some((tex_mask, img_mask, used_cb_mask)) = known_hit {
                    self.diag.end_stage(DispatchStage::ConstantBuffers);
                    let cs = {
                        let bm: &crate::memory::BufferManager = deps.buffer_manager;
                        let cb_use_mask = |_is_compute: bool, _stage: usize| qmd_cb_use_mask;
                        deps.shader_cache.get_compute_shader(
                            &code_accessor,
                            &pool_state,
                            &compute_state,
                            shader_gpu_va,
                            sampler_pool_maximum_id,
                            capabilities,
                            bm,
                            deps.memory_manager,
                            &cb_use_mask,
                            true,
                        )
                    };
                    self.diag.end_stage(DispatchStage::Shader);
                    self.bind_qmd_v3_cb_mask(
                        deps,
                        &qmd_cb_va,
                        &qmd_cb_sz,
                        qmd_cb_valid,
                        used_cb_mask,
                        cb_remap_gen,
                    );
                    self.diag.end_stage(DispatchStage::ConstantBuffers);
                    (cs, (tex_mask, img_mask), false)
                } else {
                    self.bind_qmd_v3_cb_mask(
                        deps,
                        &qmd_cb_va,
                        &qmd_cb_sz,
                        qmd_cb_valid,
                        0xFF,
                        cb_remap_gen,
                    );
                    self.diag.end_stage(DispatchStage::ConstantBuffers);
                    let cs = {
                        let bm: &crate::memory::BufferManager = deps.buffer_manager;
                        let cb_use_mask = |_is_compute: bool, _stage: usize| {
                            bm.get_compute_uniform_buffer_use_mask()
                        };
                        deps.shader_cache.get_compute_shader(
                            &code_accessor,
                            &pool_state,
                            &compute_state,
                            shader_gpu_va,
                            sampler_pool_maximum_id,
                            capabilities,
                            bm,
                            deps.memory_manager,
                            &cb_use_mask,
                            true,
                        )
                    };
                    self.diag.end_stage(DispatchStage::Shader);
                    let masks = self.record_known_qmd_v3_shader(
                        deps.memory_manager,
                        &code_accessor,
                        shader_gpu_va,
                        &cs,
                        texture_buffer_index,
                        cb_remap_gen,
                    );
                    (cs, masks, true)
                };

            let (backing_host, cpu_remap_gen) =
                self.backing_host_and_remap(deps.memory_manager, deps.physical_memory);
            self.cp_cbuf_page_cache.prepare_with_remap_gen(
                deps.buffer_manager,
                deps.memory_manager.id(),
                cpu_remap_gen,
                backing_host,
            );
            let pipeline = deps.context.renderer().pipeline();

            let mut sb_snap_hit = false;
            if let Some(Some(stage0)) = cs.shaders.first() {
                if let Some(ref info) = stage0.info {
                    if !info.s_buffers.is_empty() {
                        let remap_gen = deps.memory_manager.remap_generation();
                        let buf_gen = deps.buffer_cache.removal_generation();
                        let cur_frame = deps.buffer_cache.frame_number();
                        let sb_alignment = capabilities.storage_buffer_offset_alignment as u64;
                        if self.cp_ssbo_cache_buf_gen != buf_gen {
                            self.cp_ssbo_slot_cache =
                                [CP_SSBO_SLOT_EMPTY; TOTAL_CP_STORAGE_BUFFERS];
                            self.cp_ssbo_slot_size = [0; TOTAL_CP_STORAGE_BUFFERS];
                            self.cp_ssbo_cache_buf_gen = buf_gen;
                        }
                        // Resolve all SSBO descriptors belonging to the primary
                        // (and optional secondary) single-range CB slot directly
                        // against `backing_host` + `CbufBackingTlb` (zero copy,
                        // falling back to `physical().read()` only if cross-page
                        // non-contiguous or `backing_host.is_none()`).
                        let mut bulk_slot = usize::MAX;
                        let mut bulk_min = u64::MAX;
                        let mut bulk_end = 0u64;
                        let mut bulk_src = SbBulkSource::None;
                        let bulk_plan = &cs.compute_sb_bulk_plan;
                        let mut bulk2_slot = usize::MAX;
                        let mut bulk2_min = u64::MAX;
                        let mut bulk2_end = 0u64;
                        let mut bulk2_src = SbBulkSource::None;
                        if bulk_plan.primary_cb != usize::MAX {
                            let bounds = deps.buffer_manager.get_uniform_buffer_bounds(
                                true,
                                0,
                                bulk_plan.primary_cb,
                            );
                            if bounds.range.count() == 1 {
                                let sub = bounds.range.get_sub_range(0);
                                if sub.address() != PTE_UNMAPPED
                                    && bulk_plan.primary_end <= sub.size()
                                {
                                    let len =
                                        (bulk_plan.primary_end - bulk_plan.primary_min) as usize;
                                    let pa = sub.address().wrapping_add(bulk_plan.primary_min);
                                    if let Some(host_addr) =
                                        self.cp_cbuf_page_cache.resolve_contiguous_span(
                                            deps.memory_manager,
                                            backing_host,
                                            pa,
                                            len,
                                        )
                                    {
                                        bulk_src = SbBulkSource::Direct { host_addr, len };
                                    } else {
                                        deps.memory_manager
                                            .physical()
                                            .read(pa, &mut self.scratch_sb_bulk[..len]);
                                        bulk_src = SbBulkSource::Scratch;
                                    }
                                    bulk_slot = bulk_plan.primary_cb;
                                    bulk_min = bulk_plan.primary_min;
                                    bulk_end = bulk_plan.primary_end;
                                }
                            }
                        }
                        if bulk_plan.secondary_cb != usize::MAX {
                            let bounds = deps.buffer_manager.get_uniform_buffer_bounds(
                                true,
                                0,
                                bulk_plan.secondary_cb,
                            );
                            if bounds.range.count() == 1 {
                                let sub = bounds.range.get_sub_range(0);
                                if sub.address() != PTE_UNMAPPED
                                    && bulk_plan.secondary_end <= sub.size()
                                {
                                    let len = (bulk_plan.secondary_end - bulk_plan.secondary_min)
                                        as usize;
                                    let pa = sub.address().wrapping_add(bulk_plan.secondary_min);
                                    if let Some(host_addr) =
                                        self.cp_cbuf_page_cache.resolve_contiguous_span(
                                            deps.memory_manager,
                                            backing_host,
                                            pa,
                                            len,
                                        )
                                    {
                                        bulk2_src = SbBulkSource::Direct { host_addr, len };
                                    } else {
                                        deps.memory_manager
                                            .physical()
                                            .read(pa, &mut self.scratch_sb_bulk2[..len]);
                                        bulk2_src = SbBulkSource::Scratch;
                                    }
                                    bulk2_slot = bulk_plan.secondary_cb;
                                    bulk2_min = bulk_plan.secondary_min;
                                    bulk2_end = bulk_plan.secondary_end;
                                }
                            }
                        }
                        let frame_dump = crate::frame_dump::is_active();
                        let desc_count = info.s_buffers.len();
                        let use_desc_scratch = desc_count <= TOTAL_CP_STORAGE_BUFFERS;
                        let direct_bulk_mode = use_desc_scratch
                            && bulk_plan.all_in_bulk
                            && bulk_plan.sources.len() == desc_count
                            && (bulk_plan.primary_cb == usize::MAX
                                || bulk_slot == bulk_plan.primary_cb)
                            && (bulk_plan.secondary_cb == usize::MAX
                                || bulk2_slot == bulk_plan.secondary_cb);
                        let mut cur_valid_mask = 0u16;
                        if direct_bulk_mode {
                            // All descriptors already reside in `bulk_src` /
                            // `bulk2_src`; defer copying into `scratch_sb_descs`
                            // until `base_set_idx` way 0 misses so steady
                            // non-ping-pong compute shaders run zero-copy and
                            // zero-hash.
                            cur_valid_mask = ((1u32 << desc_count) - 1) as u16;
                        } else if use_desc_scratch {
                            // Materialize every 16-byte SSBO descriptor (from any CB
                            // slot, arbitrary offset, or multi-range CB) so 2-way
                            // `sb_snap_table` and per-slot diffing cover 100% of
                            // compute shaders, not only 2-CB contiguous layouts.
                            let mut cached_cb: (usize, u64, u64) = (usize::MAX, PTE_UNMAPPED, 0);
                            for (i, sb) in info.s_buffers.iter().enumerate() {
                                let cb_slot = usize::from(sb.sb_cb_slot);
                                if cb_slot >= TOTAL_CP_UNIFORM_BUFFERS {
                                    continue;
                                }
                                let desc_off = u64::from(sb.sb_cb_offset) * 4;
                                if cb_slot == bulk_slot
                                    && desc_off >= bulk_min
                                    && desc_off.saturating_add(16) <= bulk_end
                                {
                                    let rel = (desc_off - bulk_min) as usize;
                                    match bulk_src {
                                        SbBulkSource::Direct { host_addr, len } => {
                                            debug_assert!(rel + 16 <= len);
                                            // SAFETY: `host_addr..host_addr + len` is a
                                            // validated contiguous backing span.
                                            self.scratch_sb_descs[i] = unsafe {
                                                read_16_from_compute_host_ptr(
                                                    (host_addr as *const u8).add(rel),
                                                )
                                            };
                                        }
                                        SbBulkSource::Scratch => {
                                            self.scratch_sb_descs[i].copy_from_slice(
                                                &self.scratch_sb_bulk[rel..rel + 16],
                                            );
                                        }
                                        SbBulkSource::None => {}
                                    }
                                    cur_valid_mask |= 1u16 << i;
                                } else if cb_slot == bulk2_slot
                                    && desc_off >= bulk2_min
                                    && desc_off.saturating_add(16) <= bulk2_end
                                {
                                    let rel = (desc_off - bulk2_min) as usize;
                                    match bulk2_src {
                                        SbBulkSource::Direct { host_addr, len } => {
                                            debug_assert!(rel + 16 <= len);
                                            // SAFETY: `host_addr..host_addr + len` is a
                                            // validated contiguous backing span.
                                            self.scratch_sb_descs[i] = unsafe {
                                                read_16_from_compute_host_ptr(
                                                    (host_addr as *const u8).add(rel),
                                                )
                                            };
                                        }
                                        SbBulkSource::Scratch => {
                                            self.scratch_sb_descs[i].copy_from_slice(
                                                &self.scratch_sb_bulk2[rel..rel + 16],
                                            );
                                        }
                                        SbBulkSource::None => {}
                                    }
                                    cur_valid_mask |= 1u16 << i;
                                } else if cached_cb.0 == cb_slot {
                                    if cached_cb.1 != PTE_UNMAPPED
                                        && desc_off.saturating_add(16) <= cached_cb.2
                                    {
                                        let cpu_va = cached_cb.1.wrapping_add(desc_off);
                                        if let Some(host_addr) =
                                            self.cp_cbuf_page_cache.resolve_contiguous_span(
                                                deps.memory_manager,
                                                backing_host,
                                                cpu_va,
                                                16,
                                            )
                                        {
                                            // SAFETY: validated 16-byte backing span.
                                            self.scratch_sb_descs[i] = unsafe {
                                                read_16_from_compute_host_ptr(
                                                    host_addr as *const u8,
                                                )
                                            };
                                        } else {
                                            deps.memory_manager
                                                .physical()
                                                .read(cpu_va, &mut self.scratch_sb_descs[i]);
                                        }
                                        cur_valid_mask |= 1u16 << i;
                                    }
                                } else {
                                    let bounds = deps
                                        .buffer_manager
                                        .get_uniform_buffer_bounds(true, 0, cb_slot);
                                    if bounds.range.count() == 1 {
                                        let sub = bounds.range.get_sub_range(0);
                                        cached_cb = (cb_slot, sub.address(), sub.size());
                                        if sub.address() != PTE_UNMAPPED
                                            && desc_off.saturating_add(16) <= sub.size()
                                        {
                                            let cpu_va = sub.address().wrapping_add(desc_off);
                                            if let Some(host_addr) =
                                                self.cp_cbuf_page_cache.resolve_contiguous_span(
                                                    deps.memory_manager,
                                                    backing_host,
                                                    cpu_va,
                                                    16,
                                                )
                                            {
                                                // SAFETY: validated 16-byte backing span.
                                                self.scratch_sb_descs[i] = unsafe {
                                                    read_16_from_compute_host_ptr(
                                                        host_addr as *const u8,
                                                    )
                                                };
                                            } else {
                                                deps.memory_manager
                                                    .physical()
                                                    .read(cpu_va, &mut self.scratch_sb_descs[i]);
                                            }
                                            cur_valid_mask |= 1u16 << i;
                                        }
                                    } else if read_bounds_bytes(
                                        deps.memory_manager,
                                        bounds,
                                        desc_off,
                                        &mut self.scratch_sb_descs[i],
                                    ) {
                                        cur_valid_mask |= 1u16 << i;
                                    }
                                }
                            }
                        }
                        let can_snap = !frame_dump && use_desc_scratch;
                        let sb_stamp = SbSnapStamp {
                            remap_gen,
                            desc_count,
                        };
                        let cs_ptr = Arc::as_ptr(&cs);
                        let base_set_idx = sb_snap_set_idx(cs_ptr as usize);
                        let mut sb_snap_handled = false;
                        let mut in_place_way = false;
                        let mut diff_mask = 0u16;
                        let mut base_matched_way = None;
                        let mut quick_desc_hash = 0u64;
                        let mut keyed_set_idx = base_set_idx;
                        let mut exact_hit_set: Option<usize> = None;
                        if can_snap {
                            // Probe `base_set_idx` way 0 FIRST with zero-copy,
                            // zero-hash inline comparison so steady non-ping-pong
                            // compute shaders skip `scratch_sb_descs` materialization,
                            // `sb_snap_quick_desc_hash`, and `keyed_set_idx` probing.
                            let mut scratch_materialized = !direct_bulk_mode;
                            let w0_exact = {
                                let w0 = &self.sb_snap_table[base_set_idx][0];
                                if !w0.has_wide_slot
                                    && w0.stamp == sb_stamp
                                    && w0.valid_mask == cur_valid_mask
                                    && w0.program.as_ref().is_some_and(|prev| {
                                        prev.strong_count() > 0
                                            && std::ptr::eq(prev.as_ptr(), cs_ptr)
                                    })
                                {
                                    if direct_bulk_mode {
                                        let mut first_mismatch: Option<(usize, [u8; 16])> = None;
                                        for (i, &src) in bulk_plan.sources.iter().enumerate() {
                                            let cur = sb_bulk_desc_bytes(
                                                src,
                                                bulk_src,
                                                bulk2_src,
                                                &self.scratch_sb_bulk,
                                                &self.scratch_sb_bulk2,
                                                self.scratch_sb_descs[i],
                                            );
                                            if cur != w0.descs[i] {
                                                first_mismatch = Some((i, cur));
                                                break;
                                            }
                                        }
                                        if let Some((first_diff, first_bytes)) = first_mismatch {
                                            // Reuse the already-matched prefix from
                                            // `w0.descs` and read the tail once so
                                            // misses never double-read guest DRAM.
                                            self.scratch_sb_descs[..first_diff]
                                                .copy_from_slice(&w0.descs[..first_diff]);
                                            self.scratch_sb_descs[first_diff] = first_bytes;
                                            for (dst, &src) in self.scratch_sb_descs
                                                [first_diff + 1..desc_count]
                                                .iter_mut()
                                                .zip(&bulk_plan.sources[first_diff + 1..desc_count])
                                            {
                                                *dst = sb_bulk_desc_bytes(
                                                    src,
                                                    bulk_src,
                                                    bulk2_src,
                                                    &self.scratch_sb_bulk,
                                                    &self.scratch_sb_bulk2,
                                                    *dst,
                                                );
                                            }
                                            scratch_materialized = true;
                                            false
                                        } else {
                                            true
                                        }
                                    } else {
                                        self.scratch_sb_descs[..desc_count]
                                            .iter()
                                            .zip(&w0.descs[..desc_count])
                                            .enumerate()
                                            .all(|(i, (cur, prev))| {
                                                (cur_valid_mask & (1u16 << i)) == 0 || cur == prev
                                            })
                                    }
                                } else {
                                    false
                                }
                            };
                            if w0_exact {
                                exact_hit_set = Some(base_set_idx);
                            } else {
                                if direct_bulk_mode && !scratch_materialized {
                                    for (dst, &src) in self.scratch_sb_descs[..desc_count]
                                        .iter_mut()
                                        .zip(&bulk_plan.sources)
                                    {
                                        *dst = sb_bulk_desc_bytes(
                                            src,
                                            bulk_src,
                                            bulk2_src,
                                            &self.scratch_sb_bulk,
                                            &self.scratch_sb_bulk2,
                                            *dst,
                                        );
                                    }
                                }
                                quick_desc_hash = sb_snap_quick_desc_hash(
                                    cur_valid_mask,
                                    desc_count,
                                    &self.scratch_sb_descs,
                                );
                                keyed_set_idx =
                                    sb_snap_keyed_set_idx(cs_ptr as usize, quick_desc_hash);
                                // Probe the `(cs_ptr, quick_desc_hash)` keyed 2-way set
                                // so ping-pong (`A -> B -> A -> B`) variants hit exact
                                // snapshots without overwriting way 0.
                                let keyed_hit =
                                    self.sb_snap_table[keyed_set_idx].iter().position(|w| {
                                        !w.has_wide_slot
                                            && w.stamp == sb_stamp
                                            && w.desc_hash == quick_desc_hash
                                            && w.valid_mask == cur_valid_mask
                                            && w.program.as_ref().is_some_and(|prev| {
                                                prev.strong_count() > 0
                                                    && std::ptr::eq(prev.as_ptr(), cs_ptr)
                                            })
                                            && self.scratch_sb_descs[..desc_count]
                                                .iter()
                                                .zip(&w.descs[..desc_count])
                                                .enumerate()
                                                .all(|(i, (cur, prev))| {
                                                    (cur_valid_mask & (1u16 << i)) == 0
                                                        || cur == prev
                                                })
                                    });
                                if let Some(way_idx) = keyed_hit {
                                    promote_sb_snap_way(
                                        &mut self.sb_snap_table[keyed_set_idx],
                                        way_idx,
                                    );
                                    exact_hit_set = Some(keyed_set_idx);
                                } else {
                                    // Fall back to the `cs_ptr` base set for partial-diff
                                    // reuse (or an exact hit on way 1 if the keyed set
                                    // collided).
                                    base_matched_way =
                                        self.sb_snap_table[base_set_idx].iter().position(|w| {
                                            w.stamp == sb_stamp
                                                && w.program.as_ref().is_some_and(|prev| {
                                                    prev.strong_count() > 0
                                                        && std::ptr::eq(prev.as_ptr(), cs_ptr)
                                                })
                                        });
                                    if let Some(way_idx) = base_matched_way {
                                        let w = &self.sb_snap_table[base_set_idx][way_idx];
                                        if w.has_wide_slot {
                                            self.diag.sb_snap_miss[2] += 1;
                                        } else if w.valid_mask != cur_valid_mask {
                                            self.diag.sb_snap_miss[4] += 1;
                                        } else {
                                            for (i, (cur, prev)) in self.scratch_sb_descs
                                                [..desc_count]
                                                .iter()
                                                .zip(&w.descs[..desc_count])
                                                .enumerate()
                                            {
                                                let bit = 1u16 << i;
                                                if (cur_valid_mask & bit) != 0 && cur != prev {
                                                    diff_mask |= bit;
                                                }
                                            }
                                            promote_sb_snap_way(
                                                &mut self.sb_snap_table[base_set_idx],
                                                way_idx,
                                            );
                                            if diff_mask == 0 {
                                                exact_hit_set = Some(base_set_idx);
                                            } else {
                                                // Partial descriptor diff: reuse all unchanged
                                                // slots via single-cycle `diff_mask` bit tests.
                                                // Only update `base_set_idx[0]` in-place when
                                                // `keyed_set_idx` is a distinct set; if
                                                // `keyed_set_idx == base_set_idx`, keep way 0
                                                // intact so both ping-pong variants coexist in
                                                // the 2-way set.
                                                self.diag.sb_snap_miss[5] += 1;
                                                in_place_way = keyed_set_idx != base_set_idx;
                                            }
                                        }
                                    } else {
                                        self.diag.sb_snap_miss[1] += 1;
                                    }
                                }
                            }
                        } else if direct_bulk_mode {
                            // `frame_dump` disables snapshots (`!can_snap`) while
                            // `use_desc_scratch` remains true, so materialize
                            // `scratch_sb_descs` for the slow loop below.
                            for (dst, &src) in self.scratch_sb_descs[..desc_count]
                                .iter_mut()
                                .zip(&bulk_plan.sources)
                            {
                                *dst = sb_bulk_desc_bytes(
                                    src,
                                    bulk_src,
                                    bulk2_src,
                                    &self.scratch_sb_bulk,
                                    &self.scratch_sb_bulk2,
                                    *dst,
                                );
                            }
                        } else if !use_desc_scratch {
                            self.diag.sb_snap_miss[0] += 1;
                        }
                        if let Some(hit_set_idx) = exact_hit_set {
                            let has_dup_slot = self.sb_snap_table[hit_set_idx][0].has_dup_slot;
                            let all_bound = !has_dup_slot
                                && info.s_buffers.iter().enumerate().all(|(i, sb)| {
                                    if (cur_valid_mask & (1u16 << i)) == 0 {
                                        return true;
                                    }
                                    let slot = usize::from(sb.slot);
                                    let s = &self.sb_snap_table[hit_set_idx][0].slots[i];
                                    slot < TOTAL_CP_STORAGE_BUFFERS
                                        && self.cp_ssbo_slot_cache[slot]
                                            == (
                                                s.sb_va,
                                                u64::from(s.explicit_raw_sz),
                                                remap_gen,
                                                sb.flags,
                                            )
                                });
                            if all_bound {
                                sb_snap_hit = true;
                                sb_snap_handled = true;
                                self.diag.sb_snap_hits += 1;
                            } else {
                                self.diag.sb_snap_miss[3] += 1;
                                for (i, sb) in info.s_buffers.iter().enumerate() {
                                    if (cur_valid_mask & (1u16 << i)) == 0 {
                                        continue;
                                    }
                                    let s = &mut self.sb_snap_table[hit_set_idx][0].slots[i];
                                    let slot = usize::from(sb.slot);
                                    let slot_key = (
                                        s.sb_va,
                                        u64::from(s.explicit_raw_sz),
                                        remap_gen,
                                        sb.flags,
                                    );
                                    if !has_dup_slot
                                        && slot < TOTAL_CP_STORAGE_BUFFERS
                                        && self.cp_ssbo_slot_cache[slot] == slot_key
                                    {
                                        self.diag.sb_slot_hits += 1;
                                        continue;
                                    }
                                    let _ = Self::bind_resolved_compute_sb_slot_parts(
                                        &mut self.cp_ssbo_cache_buf_gen,
                                        &mut self.cp_ssbo_slot_cache,
                                        &mut self.cp_ssbo_slot_size,
                                        &mut self.cp_sb_noncontig,
                                        &mut self.cp_sb_va_cache,
                                        &mut self.diag,
                                        deps,
                                        capabilities,
                                        slot,
                                        s,
                                        sb.flags,
                                        sb_alignment,
                                        remap_gen,
                                        cur_frame,
                                    );
                                }
                                sb_snap_handled = true;
                            }
                        }
                        if !sb_snap_handled {
                            let partial_way = if in_place_way {
                                None
                            } else if diff_mask == 0 {
                                base_matched_way.filter(|&idx| {
                                    !self.sb_snap_table[base_set_idx][idx].has_wide_slot
                                })
                            } else {
                                // `base_matched_way` was promoted to way 0 above.
                                Some(0usize)
                            };
                            let partial_has_dup = if in_place_way {
                                self.sb_snap_table[base_set_idx][0].has_dup_slot
                            } else {
                                partial_way.is_some_and(|idx| {
                                    self.sb_snap_table[base_set_idx][idx].has_dup_slot
                                })
                            };
                            // When only 1-2 SSBO descriptors changed (typical rolling
                            // one-shot ring offset), update `base_set_idx[0]` directly
                            // in place without cloning unchanged slots into
                            // `scratch_sb_slots` or polluting `keyed_set_idx`.
                            let in_place_only = in_place_way && diff_mask.count_ones() <= 2;
                            // Hoist single-range CB `(pa, size)` across `info.s_buffers`
                            // when `desc_count > TOTAL_CP_STORAGE_BUFFERS`.
                            let mut cached_cb: (usize, u64, u64) = (usize::MAX, PTE_UNMAPPED, 0);
                            for (i, (sb, &can_be_nvn_16b)) in info
                                .s_buffers
                                .iter()
                                .zip(&cs.compute_ssbo_candidate_nvn_16b)
                                .enumerate()
                            {
                                let cb_slot = usize::from(sb.sb_cb_slot);
                                if cb_slot >= TOTAL_CP_UNIFORM_BUFFERS {
                                    continue;
                                }
                                let slot = usize::from(sb.slot);
                                let sb_desc = if use_desc_scratch {
                                    let desc_bit = 1u16 << i;
                                    if (cur_valid_mask & desc_bit) == 0 {
                                        continue;
                                    }
                                    if in_place_way && (diff_mask & desc_bit) == 0 {
                                        let s = &mut self.sb_snap_table[base_set_idx][0].slots[i];
                                        let slot_key = (
                                            s.sb_va,
                                            u64::from(s.explicit_raw_sz),
                                            remap_gen,
                                            sb.flags,
                                        );
                                        if !partial_has_dup
                                            && slot < TOTAL_CP_STORAGE_BUFFERS
                                            && self.cp_ssbo_slot_cache[slot] == slot_key
                                        {
                                            if !in_place_only {
                                                self.scratch_sb_slots[i] = s.clone();
                                            }
                                            self.diag.sb_slot_hits += 1;
                                            continue;
                                        }
                                        let _ = Self::bind_resolved_compute_sb_slot_parts(
                                            &mut self.cp_ssbo_cache_buf_gen,
                                            &mut self.cp_ssbo_slot_cache,
                                            &mut self.cp_ssbo_slot_size,
                                            &mut self.cp_sb_noncontig,
                                            &mut self.cp_sb_va_cache,
                                            &mut self.diag,
                                            deps,
                                            capabilities,
                                            slot,
                                            s,
                                            sb.flags,
                                            sb_alignment,
                                            remap_gen,
                                            cur_frame,
                                        );
                                        if !in_place_only {
                                            self.scratch_sb_slots[i] = s.clone();
                                        }
                                        continue;
                                    }
                                    let cur_desc_bytes = self.scratch_sb_descs[i];
                                    if !in_place_way {
                                        if let Some(w_idx) = partial_way {
                                            let w = &mut self.sb_snap_table[base_set_idx][w_idx];
                                            if (w.valid_mask & desc_bit) != 0
                                                && cur_desc_bytes == w.descs[i]
                                            {
                                                let s = &mut w.slots[i];
                                                let slot_key = (
                                                    s.sb_va,
                                                    u64::from(s.explicit_raw_sz),
                                                    remap_gen,
                                                    sb.flags,
                                                );
                                                if !partial_has_dup
                                                    && slot < TOTAL_CP_STORAGE_BUFFERS
                                                    && self.cp_ssbo_slot_cache[slot] == slot_key
                                                {
                                                    self.scratch_sb_slots[i] = s.clone();
                                                    self.diag.sb_slot_hits += 1;
                                                    continue;
                                                }
                                                let _ = Self::bind_resolved_compute_sb_slot_parts(
                                                    &mut self.cp_ssbo_cache_buf_gen,
                                                    &mut self.cp_ssbo_slot_cache,
                                                    &mut self.cp_ssbo_slot_size,
                                                    &mut self.cp_sb_noncontig,
                                                    &mut self.cp_sb_va_cache,
                                                    &mut self.diag,
                                                    deps,
                                                    capabilities,
                                                    slot,
                                                    s,
                                                    sb.flags,
                                                    sb_alignment,
                                                    remap_gen,
                                                    cur_frame,
                                                );
                                                self.scratch_sb_slots[i] = s.clone();
                                                continue;
                                            }
                                        }
                                    }
                                    decode_sb_descriptor_le(&cur_desc_bytes)
                                } else {
                                    let desc_off = u64::from(sb.sb_cb_offset) * 4;
                                    if cb_slot == bulk_slot
                                        && desc_off >= bulk_min
                                        && desc_off.saturating_add(16) <= bulk_end
                                    {
                                        let rel = (desc_off - bulk_min) as usize;
                                        match bulk_src {
                                            SbBulkSource::Direct { host_addr, len } => {
                                                debug_assert!(rel + 16 <= len);
                                                // SAFETY: validated contiguous backing span.
                                                let bytes = unsafe {
                                                    read_16_from_compute_host_ptr(
                                                        (host_addr as *const u8).add(rel),
                                                    )
                                                };
                                                decode_sb_descriptor_le(&bytes)
                                            }
                                            SbBulkSource::Scratch | SbBulkSource::None => {
                                                decode_sb_descriptor_le(
                                                    &self.scratch_sb_bulk[rel..],
                                                )
                                            }
                                        }
                                    } else if cb_slot == bulk2_slot
                                        && desc_off >= bulk2_min
                                        && desc_off.saturating_add(16) <= bulk2_end
                                    {
                                        let rel = (desc_off - bulk2_min) as usize;
                                        match bulk2_src {
                                            SbBulkSource::Direct { host_addr, len } => {
                                                debug_assert!(rel + 16 <= len);
                                                // SAFETY: validated contiguous backing span.
                                                let bytes = unsafe {
                                                    read_16_from_compute_host_ptr(
                                                        (host_addr as *const u8).add(rel),
                                                    )
                                                };
                                                decode_sb_descriptor_le(&bytes)
                                            }
                                            SbBulkSource::Scratch | SbBulkSource::None => {
                                                decode_sb_descriptor_le(
                                                    &self.scratch_sb_bulk2[rel..],
                                                )
                                            }
                                        }
                                    } else if cached_cb.0 == cb_slot {
                                        if cached_cb.1 == PTE_UNMAPPED
                                            || desc_off.saturating_add(16) > cached_cb.2
                                        {
                                            continue;
                                        }
                                        let cpu_va = cached_cb.1.wrapping_add(desc_off);
                                        if let Some(host_addr) =
                                            self.cp_cbuf_page_cache.resolve_contiguous_span(
                                                deps.memory_manager,
                                                backing_host,
                                                cpu_va,
                                                16,
                                            )
                                        {
                                            // SAFETY: validated 16-byte backing span.
                                            let bytes = unsafe {
                                                read_16_from_compute_host_ptr(
                                                    host_addr as *const u8,
                                                )
                                            };
                                            decode_sb_descriptor_le(&bytes)
                                        } else {
                                            read_compute_sb_descriptor_phys(
                                                deps.memory_manager,
                                                cpu_va,
                                            )
                                        }
                                    } else {
                                        let bounds = deps
                                            .buffer_manager
                                            .get_uniform_buffer_bounds(true, 0, cb_slot);
                                        if bounds.range.count() == 1 {
                                            let sub = bounds.range.get_sub_range(0);
                                            cached_cb = (cb_slot, sub.address(), sub.size());
                                            if sub.address() == PTE_UNMAPPED
                                                || desc_off.saturating_add(16) > sub.size()
                                            {
                                                continue;
                                            }
                                            let cpu_va = sub.address().wrapping_add(desc_off);
                                            if let Some(host_addr) =
                                                self.cp_cbuf_page_cache.resolve_contiguous_span(
                                                    deps.memory_manager,
                                                    backing_host,
                                                    cpu_va,
                                                    16,
                                                )
                                            {
                                                // SAFETY: validated 16-byte backing span.
                                                let bytes = unsafe {
                                                    read_16_from_compute_host_ptr(
                                                        host_addr as *const u8,
                                                    )
                                                };
                                                decode_sb_descriptor_le(&bytes)
                                            } else {
                                                read_compute_sb_descriptor_phys(
                                                    deps.memory_manager,
                                                    cpu_va,
                                                )
                                            }
                                        } else {
                                            let Some(desc) = read_compute_sb_descriptor_bounds(
                                                deps.memory_manager,
                                                bounds,
                                                desc_off,
                                            ) else {
                                                continue;
                                            };
                                            desc
                                        }
                                    }
                                };
                                let sb_va = sb_desc.pack_address();
                                // Ampere QMDv3 CB[0] carries either standard 16-byte NVN SSBO
                                // descriptors `(va_lo, va_hi, size, 0)` (4-word aligned, zero
                                // padding, non-zero size within the mapped region) OR packed
                                // 8-byte raw CUDA/DLSS kernel pointers (where word +2 is a
                                // tensor dim or next pointer and padding is non-zero / size is 0).
                                // Honor exact NVN SSBO sizes so compute `signal_modified` never
                                // falsely taints tens of megabytes of unrelated neighboring GPU
                                // allocations (such as vertex/uniform buffers), and fall back to
                                // the contiguous mapped span (up to 64 MiB) only for raw pointers.
                                const AMPERE_MAX_UNKNOWN_STORAGE_SIZE: u64 = 64 * 1024 * 1024;
                                let raw_sz = u64::from(sb_desc.size as u32);
                                let candidate_nvn_16b = can_be_nvn_16b
                                    && sb_desc.padding == 0
                                    && (4..=AMPERE_MAX_UNKNOWN_STORAGE_SIZE).contains(&raw_sz);
                                let explicit_raw_sz = if candidate_nvn_16b { raw_sz } else { 0 };
                                let slot_key = (sb_va, explicit_raw_sz, remap_gen, sb.flags);
                                if !frame_dump
                                    && slot < TOTAL_CP_STORAGE_BUFFERS
                                    && self.cp_ssbo_slot_cache[slot] == slot_key
                                {
                                    self.diag.sb_slot_hits += 1;
                                    if use_desc_scratch {
                                        let (r_pa, r_sz, r_cslot, r_multi) =
                                            deps.buffer_manager.capture_compute_sb_resolved(
                                                slot,
                                                self.cp_ssbo_cache_buf_gen,
                                            );
                                        let new_slot = SbSnapSlot {
                                            sb_va,
                                            chosen_size: self.cp_ssbo_slot_size[slot] as u32,
                                            explicit_raw_sz: explicit_raw_sz as u32,
                                            resolved_pa: r_pa,
                                            resolved_aligned_size: r_sz,
                                            resolved_cache_gen: if r_pa != PTE_UNMAPPED
                                                || r_multi.is_some()
                                            {
                                                self.cp_ssbo_cache_buf_gen
                                            } else {
                                                u64::MAX
                                            },
                                            resolved_pool_cslot: r_cslot,
                                            resolved_multi: r_multi,
                                        };
                                        if in_place_only {
                                            let w = &mut self.sb_snap_table[base_set_idx][0];
                                            w.descs[i] = self.scratch_sb_descs[i];
                                            w.slots[i] = new_slot;
                                        } else {
                                            if in_place_way {
                                                let w = &mut self.sb_snap_table[base_set_idx][0];
                                                w.descs[i] = self.scratch_sb_descs[i];
                                                w.slots[i] = new_slot.clone();
                                            }
                                            self.scratch_sb_slots[i] = new_slot;
                                        }
                                    }
                                    continue;
                                }
                                let nc_idx = cp_sb_noncontig_idx(sb_va, raw_sz);
                                let known_noncontig = candidate_nvn_16b && sb_va != 0 && {
                                    let nc = self.cp_sb_noncontig[nc_idx];
                                    nc.va == sb_va
                                        && nc.size == raw_sz
                                        && nc.remap_gen == remap_gen
                                        && nc.buf_gen == self.cp_ssbo_cache_buf_gen
                                        && nc.misses >= 2
                                };
                                // Probe the enclosing compute SSBO pool before
                                // mapped-size checks: a hit proves `[sb_va, sb_va + raw_sz)`
                                // is mapped, contiguous, and backed by a live `Buffer`,
                                // skipping both `cp_mapped_hash` and translation.
                                if candidate_nvn_16b && sb_va != 0 {
                                    if !known_noncontig {
                                        if let Some((aligned_pa, aligned_size, _)) = deps
                                            .buffer_manager
                                            .try_lookup_compute_sb_pool_with_frame(
                                                deps.memory_manager,
                                                sb_alignment,
                                                sb_va,
                                                raw_sz,
                                                remap_gen,
                                                self.cp_ssbo_cache_buf_gen,
                                                cur_frame,
                                            )
                                        {
                                            self.diag.sb_pool_hits += 1;
                                            if frame_dump {
                                                eprintln!(
                                                    "[cs-sb] sh={shader_gpu_va:#x} slot={} cb=({cb_slot},off={:#x}) va={sb_va:#x} raw_sz={:#x} pad={:#x} chosen={raw_sz:#x}",
                                                    sb.slot,
                                                    sb.sb_cb_offset,
                                                    sb_desc.size as u32,
                                                    sb_desc.padding as u32
                                                );
                                            }
                                            deps.buffer_manager
                                                .set_compute_storage_buffer_resolved(
                                                    capabilities,
                                                    slot,
                                                    sb_va,
                                                    raw_sz,
                                                    aligned_pa,
                                                    aligned_size,
                                                    sb.flags,
                                                    remap_gen,
                                                    self.cp_ssbo_cache_buf_gen,
                                                );
                                            if slot < TOTAL_CP_STORAGE_BUFFERS {
                                                self.cp_ssbo_slot_cache[slot] = slot_key;
                                                self.cp_ssbo_slot_size[slot] = raw_sz;
                                            }
                                            if use_desc_scratch {
                                                let aligned_sz_u32 =
                                                    u32::try_from(aligned_size).ok();
                                                let new_slot = SbSnapSlot {
                                                    sb_va,
                                                    chosen_size: raw_sz as u32,
                                                    explicit_raw_sz: explicit_raw_sz as u32,
                                                    resolved_pa: if aligned_sz_u32.is_some() {
                                                        aligned_pa
                                                    } else {
                                                        PTE_UNMAPPED
                                                    },
                                                    resolved_aligned_size: aligned_sz_u32
                                                        .unwrap_or(0),
                                                    resolved_cache_gen: if aligned_sz_u32.is_some()
                                                    {
                                                        self.cp_ssbo_cache_buf_gen
                                                    } else {
                                                        u64::MAX
                                                    },
                                                    resolved_pool_cslot: deps
                                                        .buffer_manager
                                                        .cp_sb_last_hit_cache_slot(),
                                                    resolved_multi: None,
                                                };
                                                if in_place_only {
                                                    let w =
                                                        &mut self.sb_snap_table[base_set_idx][0];
                                                    w.descs[i] = self.scratch_sb_descs[i];
                                                    w.slots[i] = new_slot;
                                                } else {
                                                    if in_place_way {
                                                        let w = &mut self.sb_snap_table
                                                            [base_set_idx][0];
                                                        w.descs[i] = self.scratch_sb_descs[i];
                                                        w.slots[i] = new_slot.clone();
                                                    }
                                                    self.scratch_sb_slots[i] = new_slot;
                                                }
                                            }
                                            continue;
                                        }
                                    }
                                    // Probe the 2048-entry resolved 16B SSBO cache
                                    // (covers both multi-range 16B SSBOs and contiguous
                                    // buffers evicted/conflicted out of `cp_sb_pool`).
                                    let expected_aligned = raw_sz
                                        .checked_add(sb_va & (sb_alignment - 1))
                                        .and_then(|v| u32::try_from(v).ok())
                                        .unwrap_or(0);
                                    if let Some(cached) = lookup_cp_sb_va_cache(
                                        &mut self.cp_sb_va_cache,
                                        sb_va,
                                        raw_sz,
                                        expected_aligned,
                                        remap_gen,
                                        self.cp_ssbo_cache_buf_gen,
                                    ) {
                                        let cached_pa = cached.resolved_pa;
                                        let cached_aligned_sz = cached.resolved_aligned_size;
                                        let cached_cslot = cached.resolved_pool_cslot;
                                        let cached_multi = cached.resolved_multi.clone();
                                        let mut hit_va_cache = false;
                                        if cached_pa != PTE_UNMAPPED && cached_aligned_sz != 0 {
                                            let aligned_size = u64::from(cached_aligned_sz);
                                            self.diag.sb_pool_hits += 1;
                                            if frame_dump {
                                                eprintln!(
                                                    "[cs-sb] sh={shader_gpu_va:#x} slot={} cb=({cb_slot},off={:#x}) va={sb_va:#x} raw_sz={:#x} pad={:#x} chosen={raw_sz:#x}",
                                                    sb.slot,
                                                    sb.sb_cb_offset,
                                                    sb_desc.size as u32,
                                                    sb_desc.padding as u32
                                                );
                                            }
                                            deps.buffer_manager.touch_compute_sb_pool_slot(
                                                slot,
                                                cached_cslot,
                                                cached_pa,
                                                aligned_size,
                                                self.cp_ssbo_cache_buf_gen,
                                                cur_frame,
                                            );
                                            deps.buffer_manager
                                                .set_compute_storage_buffer_resolved(
                                                    capabilities,
                                                    slot,
                                                    sb_va,
                                                    raw_sz,
                                                    cached_pa,
                                                    aligned_size,
                                                    sb.flags,
                                                    remap_gen,
                                                    self.cp_ssbo_cache_buf_gen,
                                                );
                                            hit_va_cache = true;
                                        } else if let Some(ref arc_range) = cached_multi {
                                            self.diag.sb_pool_hits += 1;
                                            if frame_dump {
                                                eprintln!(
                                                    "[cs-sb] sh={shader_gpu_va:#x} slot={} cb=({cb_slot},off={:#x}) va={sb_va:#x} raw_sz={:#x} pad={:#x} chosen={raw_sz:#x}",
                                                    sb.slot,
                                                    sb.sb_cb_offset,
                                                    sb_desc.size as u32,
                                                    sb_desc.padding as u32
                                                );
                                            }
                                            deps.buffer_manager
                                                .set_compute_storage_buffer_multi_resolved(
                                                    capabilities,
                                                    slot,
                                                    sb_va,
                                                    raw_sz,
                                                    arc_range,
                                                    sb.flags,
                                                    remap_gen,
                                                    self.cp_ssbo_cache_buf_gen,
                                                );
                                            hit_va_cache = true;
                                        }
                                        if hit_va_cache {
                                            if slot < TOTAL_CP_STORAGE_BUFFERS {
                                                self.cp_ssbo_slot_cache[slot] = slot_key;
                                                self.cp_ssbo_slot_size[slot] = raw_sz;
                                            }
                                            if use_desc_scratch {
                                                let new_slot = SbSnapSlot {
                                                    sb_va,
                                                    chosen_size: raw_sz as u32,
                                                    explicit_raw_sz: explicit_raw_sz as u32,
                                                    resolved_pa: cached_pa,
                                                    resolved_aligned_size: cached_aligned_sz,
                                                    resolved_cache_gen: self.cp_ssbo_cache_buf_gen,
                                                    resolved_pool_cslot: cached_cslot,
                                                    resolved_multi: cached_multi,
                                                };
                                                if in_place_only {
                                                    let w =
                                                        &mut self.sb_snap_table[base_set_idx][0];
                                                    w.descs[i] = self.scratch_sb_descs[i];
                                                    w.slots[i] = new_slot;
                                                } else {
                                                    if in_place_way {
                                                        let w = &mut self.sb_snap_table
                                                            [base_set_idx][0];
                                                        w.descs[i] = self.scratch_sb_descs[i];
                                                        w.slots[i] = new_slot.clone();
                                                    }
                                                    self.scratch_sb_slots[i] = new_slot;
                                                }
                                            }
                                            continue;
                                        }
                                    }
                                }
                                let is_nvn_16b_ssbo = if known_noncontig {
                                    self.diag.sb_span_hits += 1;
                                    true
                                } else if candidate_nvn_16b && sb_va != 0 {
                                    if lookup_mapped_hash(
                                        &mut self.cp_mapped_hash,
                                        sb_va,
                                        raw_sz,
                                        remap_gen,
                                    ) {
                                        self.diag.sb_span_hits += 1;
                                        true
                                    } else {
                                        let page_va = sb_va & !0xFFF;
                                        let need = (sb_va - page_va).saturating_add(raw_sz);
                                        let probe = need.max(CP_MAPPED_FORWARD_PROBE);
                                        let mapped_len =
                                            deps.memory_manager.get_mapped_size(page_va, probe);
                                        if mapped_len >= need {
                                            record_mapped_hash(
                                                &mut self.cp_mapped_hash,
                                                page_va,
                                                mapped_len,
                                                remap_gen,
                                            );
                                            true
                                        } else {
                                            false
                                        }
                                    }
                                } else {
                                    false
                                };
                                // For unknown-size raw 8-byte pointers (`!is_nvn_16b_ssbo`),
                                // stop at the end of the physically contiguous backing
                                // pool so we never sweep an unrelated adjacent
                                // `NVNmemoryPool` into a stitched 64 MiB MultiRangeBuffer
                                // or falsely `signal_modified` CPU-shared memory.
                                let size = if is_nvn_16b_ssbo {
                                    raw_sz
                                } else {
                                    let cached_span = if sb_va != 0 {
                                        lookup_contig_span(
                                            &mut self.cp_contig_spans,
                                            sb_va,
                                            remap_gen,
                                        )
                                    } else {
                                        None
                                    };
                                    if let Some((rem, _)) =
                                        cached_span.filter(|&(rem, exact_end)| {
                                            exact_end || rem >= AMPERE_MAX_UNKNOWN_STORAGE_SIZE
                                        })
                                    {
                                        self.diag.sb_span_hits += 1;
                                        rem.min(AMPERE_MAX_UNKNOWN_STORAGE_SIZE)
                                    } else {
                                        let len = self.mapped_sizes.get_contiguous_mapped_size(
                                            deps.memory_manager,
                                            sb_va,
                                            AMPERE_MAX_UNKNOWN_STORAGE_SIZE,
                                        );
                                        record_contig_span(
                                            &mut self.cp_contig_spans,
                                            sb_va,
                                            len,
                                            len < AMPERE_MAX_UNKNOWN_STORAGE_SIZE,
                                            remap_gen,
                                        );
                                        len
                                    }
                                };
                                if !is_nvn_16b_ssbo && sb_va != 0 && size > 0 {
                                    if let Some((aligned_pa, aligned_size, _)) =
                                        deps.buffer_manager.try_lookup_compute_sb_pool_with_frame(
                                            deps.memory_manager,
                                            sb_alignment,
                                            sb_va,
                                            size,
                                            remap_gen,
                                            self.cp_ssbo_cache_buf_gen,
                                            cur_frame,
                                        )
                                    {
                                        self.diag.sb_pool_hits += 1;
                                        if frame_dump {
                                            eprintln!(
                                                "[cs-sb] sh={shader_gpu_va:#x} slot={} cb=({cb_slot},off={:#x}) va={sb_va:#x} raw_sz={:#x} pad={:#x} chosen={size:#x}",
                                                sb.slot,
                                                sb.sb_cb_offset,
                                                sb_desc.size as u32,
                                                sb_desc.padding as u32
                                            );
                                        }
                                        deps.buffer_manager.set_compute_storage_buffer_resolved(
                                            capabilities,
                                            slot,
                                            sb_va,
                                            size,
                                            aligned_pa,
                                            aligned_size,
                                            sb.flags,
                                            remap_gen,
                                            self.cp_ssbo_cache_buf_gen,
                                        );
                                        if slot < TOTAL_CP_STORAGE_BUFFERS {
                                            self.cp_ssbo_slot_cache[slot] = slot_key;
                                            self.cp_ssbo_slot_size[slot] = size;
                                        }
                                        if use_desc_scratch {
                                            let aligned_sz_u32 = u32::try_from(aligned_size).ok();
                                            let new_slot = SbSnapSlot {
                                                sb_va,
                                                chosen_size: size as u32,
                                                explicit_raw_sz: explicit_raw_sz as u32,
                                                resolved_pa: if aligned_sz_u32.is_some() {
                                                    aligned_pa
                                                } else {
                                                    PTE_UNMAPPED
                                                },
                                                resolved_aligned_size: aligned_sz_u32.unwrap_or(0),
                                                resolved_cache_gen: if aligned_sz_u32.is_some() {
                                                    self.cp_ssbo_cache_buf_gen
                                                } else {
                                                    u64::MAX
                                                },
                                                resolved_pool_cslot: deps
                                                    .buffer_manager
                                                    .cp_sb_last_hit_cache_slot(),
                                                resolved_multi: None,
                                            };
                                            if in_place_only {
                                                let w = &mut self.sb_snap_table[base_set_idx][0];
                                                w.descs[i] = self.scratch_sb_descs[i];
                                                w.slots[i] = new_slot;
                                            } else {
                                                if in_place_way {
                                                    let w =
                                                        &mut self.sb_snap_table[base_set_idx][0];
                                                    w.descs[i] = self.scratch_sb_descs[i];
                                                    w.slots[i] = new_slot.clone();
                                                }
                                                self.scratch_sb_slots[i] = new_slot;
                                            }
                                        }
                                        continue;
                                    }
                                }
                                if is_nvn_16b_ssbo {
                                    self.diag.sb_slow_16b += 1;
                                } else {
                                    self.diag.sb_slow_raw += 1;
                                }
                                if frame_dump {
                                    eprintln!(
                                        "[cs-sb] sh={shader_gpu_va:#x} slot={} cb=({cb_slot},off={:#x}) va={sb_va:#x} raw_sz={:#x} pad={:#x} chosen={size:#x}",
                                        sb.slot,
                                        sb.sb_cb_offset,
                                        sb_desc.size as u32,
                                        sb_desc.padding as u32
                                    );
                                }
                                let is_multi_range =
                                    deps.buffer_manager.set_compute_storage_buffer(
                                        deps.buffer_cache,
                                        deps.memory_manager,
                                        capabilities,
                                        slot,
                                        sb_va,
                                        size,
                                        sb.flags,
                                    );
                                let post_buf_gen = deps.buffer_cache.removal_generation();
                                if post_buf_gen != self.cp_ssbo_cache_buf_gen {
                                    self.cp_ssbo_slot_cache =
                                        [CP_SSBO_SLOT_EMPTY; TOTAL_CP_STORAGE_BUFFERS];
                                    self.cp_ssbo_slot_size = [0; TOTAL_CP_STORAGE_BUFFERS];
                                    self.cp_ssbo_cache_buf_gen = post_buf_gen;
                                }
                                if use_desc_scratch || (is_nvn_16b_ssbo && sb_va != 0) {
                                    let (r_pa, r_sz, r_cslot, mut r_multi) = deps
                                        .buffer_manager
                                        .capture_compute_sb_resolved(slot, post_buf_gen);
                                    if is_nvn_16b_ssbo && sb_va != 0 {
                                        let cache_multi = if use_desc_scratch {
                                            r_multi.clone()
                                        } else {
                                            r_multi.take()
                                        };
                                        insert_cp_sb_va_cache(
                                            &mut self.cp_sb_va_cache,
                                            sb_va,
                                            raw_sz,
                                            remap_gen,
                                            r_pa,
                                            r_sz,
                                            post_buf_gen,
                                            r_cslot,
                                            cache_multi,
                                        );
                                    }
                                    if use_desc_scratch {
                                        let new_slot = SbSnapSlot {
                                            sb_va,
                                            chosen_size: size as u32,
                                            explicit_raw_sz: explicit_raw_sz as u32,
                                            resolved_pa: r_pa,
                                            resolved_aligned_size: r_sz,
                                            resolved_cache_gen: if r_pa != PTE_UNMAPPED
                                                || r_multi.is_some()
                                            {
                                                post_buf_gen
                                            } else {
                                                u64::MAX
                                            },
                                            resolved_pool_cslot: r_cslot,
                                            resolved_multi: r_multi,
                                        };
                                        if in_place_only {
                                            let w = &mut self.sb_snap_table[base_set_idx][0];
                                            w.descs[i] = self.scratch_sb_descs[i];
                                            w.slots[i] = new_slot;
                                        } else {
                                            if in_place_way {
                                                let w = &mut self.sb_snap_table[base_set_idx][0];
                                                w.descs[i] = self.scratch_sb_descs[i];
                                                w.slots[i] = new_slot.clone();
                                            }
                                            self.scratch_sb_slots[i] = new_slot;
                                        }
                                    }
                                }
                                if is_nvn_16b_ssbo
                                    && is_multi_range
                                    && sb_va != 0
                                    && !known_noncontig
                                {
                                    let e = &mut self.cp_sb_noncontig[nc_idx];
                                    if e.va == sb_va
                                        && e.size == raw_sz
                                        && e.remap_gen == remap_gen
                                        && e.buf_gen == post_buf_gen
                                    {
                                        e.misses = e.misses.saturating_add(1).min(2);
                                    } else {
                                        *e = NonContigSbEntry {
                                            va: sb_va,
                                            size: raw_sz,
                                            remap_gen,
                                            buf_gen: post_buf_gen,
                                            misses: 1,
                                        };
                                    }
                                }
                                if slot < TOTAL_CP_STORAGE_BUFFERS {
                                    self.cp_ssbo_slot_cache[slot] = slot_key;
                                    self.cp_ssbo_slot_size[slot] = size;
                                }
                            }
                            if can_snap && in_place_only {
                                self.sb_snap_table[base_set_idx][0].desc_hash = quick_desc_hash;
                                if keyed_set_idx != base_set_idx
                                    && self.note_sb_snap_in_place_hash(
                                        cs_ptr as usize,
                                        quick_desc_hash,
                                    )
                                {
                                    // Promote recurring 1-2-slot ping-pong variants into
                                    // `keyed_set_idx` on their 2nd occurrence so subsequent
                                    // dispatches hit `keyed_set_idx` in O(1).
                                    let keyed_existing =
                                        self.sb_snap_table[keyed_set_idx].iter().position(|w| {
                                            w.stamp == sb_stamp
                                                && w.desc_hash == quick_desc_hash
                                                && w.program.as_ref().is_some_and(|prev| {
                                                    prev.strong_count() > 0
                                                        && std::ptr::eq(prev.as_ptr(), cs_ptr)
                                                })
                                        });
                                    promote_sb_snap_way(
                                        &mut self.sb_snap_table[keyed_set_idx],
                                        keyed_existing.unwrap_or(SB_SNAP_WAYS - 1),
                                    );
                                    let (src_valid_mask, src_has_dup, src_has_wide, src_descs) = {
                                        let base = &self.sb_snap_table[base_set_idx][0];
                                        for k in 0..desc_count {
                                            self.scratch_sb_slots[k] = base.slots[k].clone();
                                        }
                                        (
                                            base.valid_mask,
                                            base.has_dup_slot,
                                            base.has_wide_slot,
                                            base.descs,
                                        )
                                    };
                                    let w = &mut self.sb_snap_table[keyed_set_idx][0];
                                    if keyed_existing.is_none() {
                                        w.program = Some(Arc::downgrade(&cs));
                                    }
                                    w.stamp = sb_stamp;
                                    w.desc_hash = quick_desc_hash;
                                    w.valid_mask = src_valid_mask;
                                    w.has_dup_slot = src_has_dup;
                                    w.has_wide_slot = src_has_wide;
                                    w.descs[..desc_count].copy_from_slice(&src_descs[..desc_count]);
                                    w.slots[..desc_count]
                                        .clone_from_slice(&self.scratch_sb_slots[..desc_count]);
                                }
                            } else if can_snap {
                                let (has_dup_slot, has_wide_slot) = if in_place_way {
                                    let base = &mut self.sb_snap_table[base_set_idx][0];
                                    base.desc_hash = quick_desc_hash;
                                    (base.has_dup_slot, base.has_wide_slot)
                                } else {
                                    let mut slot_mask = 0u16;
                                    let mut has_dup = false;
                                    let mut has_wide = false;
                                    for (i, sb) in info.s_buffers.iter().enumerate() {
                                        if (cur_valid_mask & (1u16 << i)) == 0 {
                                            continue;
                                        }
                                        let s = usize::from(sb.slot);
                                        if s < TOTAL_CP_STORAGE_BUFFERS {
                                            let bit = 1u16 << s;
                                            if (slot_mask & bit) != 0 {
                                                has_dup = true;
                                            }
                                            slot_mask |= bit;
                                        } else {
                                            has_wide = true;
                                        }
                                    }
                                    (has_dup, has_wide)
                                };
                                // Always record the exact `(cs_ptr, quick_desc_hash)`
                                // snapshot into `keyed_set_idx` so ping-pong variants
                                // retain both `A` and `B` without overwriting way 0.
                                let keyed_existing =
                                    self.sb_snap_table[keyed_set_idx].iter().position(|w| {
                                        w.stamp == sb_stamp
                                            && w.desc_hash == quick_desc_hash
                                            && w.program.as_ref().is_some_and(|prev| {
                                                prev.strong_count() > 0
                                                    && std::ptr::eq(prev.as_ptr(), cs_ptr)
                                            })
                                    });
                                promote_sb_snap_way(
                                    &mut self.sb_snap_table[keyed_set_idx],
                                    keyed_existing.unwrap_or(SB_SNAP_WAYS - 1),
                                );
                                let w = &mut self.sb_snap_table[keyed_set_idx][0];
                                if keyed_existing.is_none() {
                                    w.program = Some(Arc::downgrade(&cs));
                                }
                                w.stamp = sb_stamp;
                                w.desc_hash = quick_desc_hash;
                                w.valid_mask = cur_valid_mask;
                                w.has_dup_slot = has_dup_slot;
                                w.has_wide_slot = has_wide_slot;
                                w.descs[..desc_count]
                                    .copy_from_slice(&self.scratch_sb_descs[..desc_count]);
                                w.slots[..desc_count]
                                    .clone_from_slice(&self.scratch_sb_slots[..desc_count]);
                                // Seed `base_set_idx` way 0 on cold miss when
                                // distinct from `keyed_set_idx` so steady
                                // follow-ups hit `base_set_idx[0]` zero-copy &
                                // zero-hash (skipping redundant double
                                // `Arc::downgrade` when `keyed_set_idx == base_set_idx`).
                                if !in_place_way && keyed_set_idx != base_set_idx {
                                    promote_sb_snap_way(
                                        &mut self.sb_snap_table[base_set_idx],
                                        base_matched_way.unwrap_or(SB_SNAP_WAYS - 1),
                                    );
                                    let bw = &mut self.sb_snap_table[base_set_idx][0];
                                    if base_matched_way.is_none() {
                                        bw.program = Some(Arc::downgrade(&cs));
                                    }
                                    bw.stamp = sb_stamp;
                                    bw.desc_hash = quick_desc_hash;
                                    bw.valid_mask = cur_valid_mask;
                                    bw.has_dup_slot = has_dup_slot;
                                    bw.has_wide_slot = has_wide_slot;
                                    bw.descs[..desc_count]
                                        .copy_from_slice(&self.scratch_sb_descs[..desc_count]);
                                    bw.slots[..desc_count]
                                        .clone_from_slice(&self.scratch_sb_slots[..desc_count]);
                                }
                            }
                        }
                    }
                }
            }

            if !sb_snap_hit
                && deps.buffer_manager.has_unaligned_storage_buffers()
                    != compute_state.has_unaligned_storage_buffer
            {
                self.diag.sb_refetches += 1;
                if !did_eager_cb_bind {
                    self.bind_qmd_v3_cb_mask(
                        deps,
                        &qmd_cb_va,
                        &qmd_cb_sz,
                        qmd_cb_valid,
                        0xFF,
                        cb_remap_gen,
                    );
                }
                compute_state = GpuChannelComputeState::new(
                    qmd.v3_cta_thread_dimension0().max(1),
                    qmd.v3_cta_thread_dimension1().max(1),
                    qmd.v3_cta_thread_dimension2().max(1),
                    local_memory_size,
                    shared_memory_size,
                    deps.buffer_manager.has_unaligned_storage_buffers(),
                );
                let bm: &crate::memory::BufferManager = deps.buffer_manager;
                let cb_use_mask =
                    |_is_compute: bool, _stage: usize| bm.get_compute_uniform_buffer_use_mask();
                cs = deps.shader_cache.get_compute_shader(
                    &code_accessor,
                    &pool_state,
                    &compute_state,
                    shader_gpu_va,
                    sampler_pool_maximum_id,
                    capabilities,
                    bm,
                    deps.memory_manager,
                    &cb_use_mask,
                    true,
                );
                precomputed_cb_masks = self.record_known_qmd_v3_shader(
                    deps.memory_manager,
                    &code_accessor,
                    shader_gpu_va,
                    &cs,
                    texture_buffer_index,
                    cb_remap_gen,
                );
            }

            self.diag.end_stage(DispatchStage::StorageBuffers);

            deps.buffer_manager
                .set_compute_program_buffer_bindings_with_sizes(
                    &cs,
                    cs.host_program.ubo_used_sizes(),
                );
            let has_tex_or_img = cs
                .bindings
                .texture_bindings
                .first()
                .is_some_and(|v| !v.is_empty())
                || cs
                    .bindings
                    .image_bindings
                    .first()
                    .is_some_and(|v| !v.is_empty());
            static NO_DLSS_HLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static HMMA_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let allow_replace =
                !*NO_DLSS_HLE.get_or_init(|| std::env::var_os("RYUJINX_NO_DLSS_HLE").is_some());
            let defer_store_blacklist =
                allow_replace && (cs.uses_hmma || self.pending_hmma_tensor_chain.len() >= 2);
            let had_pending_rb_before_tex = deps.context.has_pending_readback_sync();
            if has_tex_or_img {
                let samp_key = (
                    sampler_pool_gpu_va,
                    sampler_pool_maximum_id,
                    qmd.v3_sampler_index(),
                );
                if self.last_cp_sampler_pool != Some(samp_key) {
                    self.last_cp_sampler_pool = Some(samp_key);
                    deps.texture_manager.set_compute_sampler_pool(
                        sampler_pool_gpu_va,
                        sampler_pool_maximum_id,
                        samp_key.2,
                    );
                }
                let tex_key = (texture_pool_gpu_va, texture_pool_maximum_id);
                if self.last_cp_texture_pool != Some(tex_key) {
                    self.last_cp_texture_pool = Some(tex_key);
                    deps.texture_manager
                        .set_compute_texture_pool(texture_pool_gpu_va, texture_pool_maximum_id);
                }
                let tbi_changed = self.last_cp_tbi != Some(texture_buffer_index);
                if tbi_changed {
                    self.last_cp_tbi = Some(texture_buffer_index);
                    deps.texture_manager
                        .set_compute_texture_buffer_index(texture_buffer_index);
                }
                let mgr_has_bindings = deps.texture_manager.compute().binding_count(0) > 0
                    || deps.texture_manager.compute().image_binding_count(0) > 0;
                let same_tex_prog = mgr_has_bindings
                    && self.last_cp_tex_program.as_ref().is_some_and(|prev| {
                        prev.strong_count() > 0 && std::ptr::eq(prev.as_ptr(), Arc::as_ptr(&cs))
                    });
                if !same_tex_prog {
                    self.last_cp_tex_program = Some(Arc::downgrade(&cs));
                    let (tex_arc, img_arc) = self.get_or_cache_compute_bindings(&cs);
                    deps.texture_manager
                        .set_compute_bindings_arc(tex_arc, img_arc);
                }
                if !same_tex_prog || tbi_changed {
                    self.last_cp_tex_cb_mask = precomputed_cb_masks.0;
                    self.last_cp_img_cb_mask = precomputed_cb_masks.1;
                }
                // Images that a shader stores to cannot stay scaled, unless the upscaler
                // HLE below replaces the shader. That is only known after the commit.
                if defer_store_blacklist {
                    deps.texture_manager.set_defer_compute_store_blacklist(true);
                }
                deps.texture_manager.set_compute_image_track_mode(
                    self.compute_image_track_mode(cs.uses_hmma, allow_replace),
                );
                self.cp_cbuf_page_cache
                    .set_slot_va_sizes_qmd_v3(&qmd_cb_va, &qmd_cb_sz);
                commit_compute_textures(
                    deps,
                    &cs,
                    self.last_cp_tex_cb_mask,
                    self.last_cp_img_cb_mask,
                    backing_host,
                    &mut self.cp_cbuf_page_cache,
                );
                if defer_store_blacklist {
                    deps.texture_manager
                        .set_defer_compute_store_blacklist(false);
                }
            }
            self.diag.end_stage(DispatchStage::Textures);
            let has_writable_ssbo = cs.compute_has_writable_ssbo;
            let mut hmma_accelerated = false;
            if cs.uses_hmma {
                self.has_seen_hmma_shader = true;
                let trace =
                    *HMMA_TRACE.get_or_init(|| std::env::var_os("RYUJINX_HMMA_TRACE").is_some());
                let dst_empty = !has_tex_or_img
                    || deps
                        .texture_manager
                        .compute()
                        .last_written_images()
                        .is_empty();
                if allow_replace && has_writable_ssbo && dst_empty {
                    if self.pending_hmma_chain_src_color.is_none() && has_tex_or_img {
                        self.pending_hmma_chain_src_color =
                            deps.texture_manager.best_compute_color_input();
                    }
                    if self.pending_hmma_tensor_chain.len() < 64 {
                        self.pending_hmma_tensor_chain.push(shader_gpu_va);
                    }
                    // Skip intermediate DLSS neural-network tensor passes starting from
                    // Frame 1 whenever a color input is already captured for the final
                    // HLE upscaler pass — avoids compiling giant HMMA compute PSOs (~22s
                    // each on Intel Vulkan) whose SSBO outputs are never consumed.
                    if self.confirmed_hmma_tensor_shaders.contains(&shader_gpu_va)
                        || self.pending_hmma_chain_src_color.is_some()
                        || self.last_non_hmma_color_input.is_some()
                        || deps.texture_manager.has_last_gfx_color_rt()
                    {
                        hmma_accelerated = true;
                    }
                    if trace && !self.confirmed_hmma_tensor_shaders.contains(&shader_gpu_va) {
                        let _ = deps.texture_manager.try_accelerate_hmma_upscaler(
                            shader_gpu_va,
                            (grid_w, grid_h, grid_d),
                            cs.uses_global_bda,
                            has_writable_ssbo,
                            true,
                            cs.hmma_srgb_to_linear,
                            self.pending_hmma_chain_src_color.as_ref(),
                            self.last_non_hmma_color_input.as_ref(),
                            false,
                            true,
                        );
                    }
                } else if has_tex_or_img {
                    let in_hmma_chain = self.pending_hmma_tensor_chain.len() >= 2;
                    hmma_accelerated = deps.texture_manager.try_accelerate_hmma_upscaler(
                        shader_gpu_va,
                        (grid_w, grid_h, grid_d),
                        cs.uses_global_bda,
                        has_writable_ssbo,
                        in_hmma_chain,
                        cs.hmma_srgb_to_linear,
                        self.pending_hmma_chain_src_color.as_ref(),
                        self.last_non_hmma_color_input.as_ref(),
                        allow_replace,
                        trace,
                    );
                    if hmma_accelerated {
                        for va in self.pending_hmma_tensor_chain.drain(..) {
                            self.confirmed_hmma_tensor_shaders.insert(va);
                        }
                        self.pending_hmma_chain_src_color = None;
                        self.last_non_hmma_color_input = None;
                    } else {
                        self.pending_hmma_tensor_chain.clear();
                        self.pending_hmma_chain_src_color = None;
                    }
                } else {
                    self.pending_hmma_tensor_chain.clear();
                    self.pending_hmma_chain_src_color = None;
                }
            } else if self.has_seen_hmma_shader {
                let dst_empty = !has_tex_or_img
                    || deps
                        .texture_manager
                        .compute()
                        .last_written_images()
                        .is_empty();
                if allow_replace && self.pending_hmma_tensor_chain.len() >= 2 && !dst_empty {
                    let trace = *HMMA_TRACE
                        .get_or_init(|| std::env::var_os("RYUJINX_HMMA_TRACE").is_some());
                    // Multi-pass Switch 2 DLSS UNet chains often finish with a
                    // non-HMMA reconstruction compute shader (FP16/FP32 vector ops)
                    // that combines the skipped HMMA SSBO tensors with the low-res
                    // color/depth/motion inputs to produce the upscaled display
                    // image (e.g. Fast Fusion 540p -> 1080p). Accelerate it cleanly
                    // with our native GPU linear upscaler instead of running it on
                    // uninitialized SSBOs.
                    hmma_accelerated = deps.texture_manager.try_accelerate_hmma_upscaler(
                        shader_gpu_va,
                        (grid_w, grid_h, grid_d),
                        cs.uses_global_bda,
                        has_writable_ssbo,
                        true,
                        cs.hmma_srgb_to_linear,
                        self.pending_hmma_chain_src_color.as_ref(),
                        self.last_non_hmma_color_input.as_ref(),
                        allow_replace,
                        trace,
                    );
                    if hmma_accelerated {
                        for va in self.pending_hmma_tensor_chain.drain(..) {
                            self.confirmed_hmma_tensor_shaders.insert(va);
                        }
                        self.pending_hmma_chain_src_color = None;
                        self.last_non_hmma_color_input = None;
                    } else {
                        self.pending_hmma_tensor_chain.clear();
                        self.pending_hmma_chain_src_color = None;
                        self.last_non_hmma_color_input = if allow_replace && has_tex_or_img {
                            deps.texture_manager.best_compute_color_input()
                        } else {
                            None
                        };
                    }
                } else {
                    self.pending_hmma_tensor_chain.clear();
                    self.pending_hmma_chain_src_color = None;
                    self.last_non_hmma_color_input = if allow_replace && has_tex_or_img {
                        deps.texture_manager.best_compute_color_input()
                    } else {
                        None
                    };
                }
            }
            if has_tex_or_img && defer_store_blacklist {
                if hmma_accelerated {
                    deps.texture_manager
                        .discard_deferred_compute_store_blacklists();
                } else if deps
                    .texture_manager
                    .flush_deferred_compute_store_blacklists()
                {
                    // The commit bound host textures that were just replaced;
                    // HMMA classification already ran, so disable image tracking.
                    deps.texture_manager
                        .set_compute_image_track_mode(ComputeImageTrackMode::None);
                    commit_compute_textures(
                        deps,
                        &cs,
                        self.last_cp_tex_cb_mask,
                        self.last_cp_img_cb_mask,
                        backing_host,
                        &mut self.cp_cbuf_page_cache,
                    );
                }
            }
            self.diag.end_stage(DispatchStage::Upscaler);
            let tex_armed_readback = has_tex_or_img
                && !had_pending_rb_before_tex
                && deps.context.has_pending_readback_sync();
            let mut indirect_range: Option<ryujinx_graphics_gal::BufferRange> = None;
            let mut is_grid_empty = false;
            if !hmma_accelerated {
                if let Some(ind_va) = indirect_grid_gpu_va {
                    let mr = deps.buffer_cache.translate_and_create_multi_buffers(
                        deps.memory_manager,
                        ind_va,
                        12,
                        crate::memory::BufferStage::Indirect,
                    );
                    let br = deps.buffer_cache.get_buffer_range_from_multi(
                        &mr,
                        crate::memory::BufferStage::Indirect,
                        false,
                    );
                    if br.handle != ryujinx_graphics_gal::BufferHandle::NULL {
                        indirect_range = Some(br);
                    }
                    if indirect_range.is_none() {
                        // Fallback when the indirect range is unmapped: flush & read 12 bytes.
                        let mut buf = [0u8; 12];
                        deps.memory_manager.read_bytes_into(ind_va, &mut buf, true);
                        grid_w = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                        grid_h = i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                        grid_d = i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
                    }
                }
                // With an indirect range, the grid of the QMD is a mere placeholder that
                // tends to be empty: only the GPU knows the actual one.
                is_grid_empty = indirect_range.is_none() && is_empty_grid(grid_w, grid_h, grid_d);
                if let Some(host_program) = cs.host_program.as_any().downcast_ref::<R::Program>() {
                    pipeline.set_program(host_program);
                }
                self.diag.end_stage(DispatchStage::Dispatch);
                if cs.uses_global_bda
                    && !is_grid_empty
                    && deps.context.capabilities().supports_buffer_device_address
                {
                    let diag_bda = self.diag.last.is_some();
                    let t_prep = diag_bda.then(std::time::Instant::now);
                    let sequence = deps
                        .guest_writes
                        .prepare_bda_sync(deps.context, deps.buffer_cache);
                    if let Some(t0) = t_prep {
                        self.diag.bda_prep_ns +=
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    }
                    self.diag.bda_dispatches += 1;
                    self.diag.bda_write_dispatches += u64::from(cs.uses_global_bda_write);
                    let search_due = deps.buffer_cache.is_bda_search_due(sequence);
                    self.diag.bda_searches += u64::from(search_due);
                    let bda_key = BdaSyncKey::capture(deps);
                    let cur_unoverlaid_gen =
                        crate::memory::bda_page_table::bda_unoverlaid_gen_for_mm(
                            deps.memory_manager.id(),
                        );
                    let all_buffers_overlaid = self.last_bda_writes_raw
                        && self.last_bda_unoverlaid_gen == cur_unoverlaid_gen;
                    let write_overlay_ok = !cs.uses_global_bda_write || all_buffers_overlaid;
                    let page_table_clean = self.last_bda_l1_addr != 0
                        && write_overlay_ok
                        && self
                            .last_bda_sync_key
                            .is_some_and(|prev| prev.matches(bda_key, all_buffers_overlaid));
                    if page_table_clean {
                        self.diag.bda_key_hits += 1;
                        if self.bda_l1_needs_rebind
                            || deps.support_buffer_updater.bda_page_table_address()
                                != self.last_bda_l1_addr
                        {
                            deps.support_buffer_updater
                                .set_bda_page_table_address(self.last_bda_l1_addr);
                            self.bda_l1_needs_rebind = false;
                            self.diag.bda_l1_rebinds += 1;
                        }
                        // Page table and `SupportBuffer` L1 address are already up
                        // to date for this channel; only run CPU->GPU BDA buffer
                        // synchronization if tracked/inline writes are pending.
                        if deps.buffer_cache.has_pending_bda_sync(sequence) {
                            let t_buf = diag_bda.then(std::time::Instant::now);
                            deps.buffer_cache.synchronize_bda_buffers(sequence);
                            if let Some(t0) = t_buf {
                                self.diag.bda_buf_ns +=
                                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            }
                        }
                    } else {
                        self.diag.bda_key_misses += 1;
                        let miss_idx = if let Some(prev) = self.last_bda_sync_key {
                            if write_overlay_ok {
                                [
                                    (prev.cache_id == bda_key.cache_id, 1usize),
                                    (prev.remap_gen == bda_key.remap_gen, 2),
                                    (prev.backing_gen == bda_key.backing_gen, 3),
                                    (prev.eviction_gen == bda_key.eviction_gen, 4),
                                    (prev.delta_cursor == bda_key.delta_cursor, 5),
                                    (
                                        all_buffers_overlaid
                                            || prev.divergence_gen == bda_key.divergence_gen,
                                        6,
                                    ),
                                    (prev.tex_gen_bucket == bda_key.tex_gen_bucket, 7),
                                    (prev.bda_evict_gen == bda_key.bda_evict_gen, 8),
                                    (prev.hole_slab_dirty_gen == bda_key.hole_slab_dirty_gen, 9),
                                ]
                                .into_iter()
                                .find_map(|(same, idx)| (!same).then_some(idx))
                                .unwrap_or(10)
                            } else {
                                0
                            }
                        } else {
                            1
                        };
                        self.diag.bda_miss_reasons[miss_idx] += 1;
                        let t_pt = diag_bda.then(std::time::Instant::now);
                        deps.support_buffer_updater.sync_bda_page_table(
                            deps.context.renderer(),
                            deps.buffer_cache,
                            deps.texture_cache,
                            deps.memory_manager,
                            sequence,
                            cs.uses_global_bda_write,
                        );
                        if let Some(t0) = t_pt {
                            let total_ns =
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            let buf_ns = crate::memory::bda_page_table::take_last_sync_buf_ns()
                                .min(total_ns);
                            let pt_ns = total_ns - buf_ns;
                            self.diag.bda_pt_ns += pt_ns;
                            self.diag.bda_buf_ns += buf_ns;
                            self.diag.bda_miss_ns[miss_idx] += pt_ns;
                        }
                        let l1_addr = deps.support_buffer_updater.bda_page_table_address();
                        self.last_bda_l1_addr = l1_addr;
                        self.bda_l1_needs_rebind = false;
                        if l1_addr == 0 {
                            self.last_bda_sync_key = None;
                            self.last_bda_writes_raw = false;
                        } else {
                            self.last_bda_sync_key = Some(BdaSyncKey::capture(deps));
                            let after_unoverlaid_gen =
                                crate::memory::bda_page_table::bda_unoverlaid_gen_for_mm(
                                    deps.memory_manager.id(),
                                );
                            if cs.uses_global_bda_write {
                                self.last_bda_writes_raw = true;
                                self.last_bda_unoverlaid_gen = after_unoverlaid_gen;
                            } else if !(self.last_bda_writes_raw
                                && self.last_bda_unoverlaid_gen == after_unoverlaid_gen)
                            {
                                self.last_bda_writes_raw = false;
                            }
                        }
                    }
                }
                self.diag.end_stage(DispatchStage::BdaTable);
                let shader_scratch_stride = cs.host_program.shared_mem_scratch_stride_bytes();
                if (shader_scratch_stride > 0
                    || shared_memory_size > capabilities.maximum_compute_shared_memory_size)
                    && capabilities.supports_buffer_device_address
                {
                    let stride = shader_scratch_stride
                        .max((u64::from(shared_memory_size as u32) + 15) & !15)
                        .max(16);
                    let total_wgs = if indirect_range.is_some() {
                        // Indirect dispatch grid dimensions live on the GPU;
                        // `ensure_shared_mem_scratch` indexes slots with a
                        // power-of-2 ring mask, so reserving 1024 slots keeps
                        // concurrent workgroups collision-free without a CPU readback.
                        1024
                    } else {
                        u64::from(grid_w.max(1) as u32)
                            .saturating_mul(u64::from(grid_h.max(1) as u32))
                            .saturating_mul(u64::from(grid_d.max(1) as u32))
                    };
                    deps.support_buffer_updater.ensure_shared_mem_scratch(
                        deps.context.renderer(),
                        total_wgs,
                        stride,
                    );
                }
                deps.buffer_manager.commit_compute_bindings(
                    deps.context.renderer(),
                    deps.buffer_cache,
                    deps.support_buffer_updater,
                    has_writable_ssbo || cs.uses_global_bda_write,
                );
                self.diag.end_stage(DispatchStage::Buffers);
            }
            if crate::frame_dump::is_active() {
                deps.texture_manager.frame_dump_flush_gfx();
            }
            if crate::frame_dump::is_active() {
                eprintln!(
                    "[cs-meta] sh={shader_gpu_va:#x} grid=({grid_w},{grid_h},{grid_d}) smem={shared_memory_size} lmem={local_memory_size} bda={}",
                    cs.uses_global_bda
                );
            }
            static CS_INSPECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *CS_INSPECT.get_or_init(|| std::env::var_os("RYUJINX_CS_INSPECT").is_some())
                && grid_w == 1
                && grid_h == 1
                && grid_d == 1
            {
                if let Some(Some(stage0)) = cs.shaders.first() {
                    if let Some(ref info) = stage0.info {
                        if info.s_buffers.len() >= 9 {
                            let mut s = format!(
                                "[cs-in] sh={shader_gpu_va:#x} smem={shared_memory_size} lmem={local_memory_size}"
                            );
                            for sb in &info.s_buffers {
                                if !matches!(sb.slot, 0 | 3 | 4 | 5) {
                                    continue;
                                }
                                let cb_slot = usize::from(sb.sb_cb_slot);
                                if cb_slot >= TOTAL_CP_UNIFORM_BUFFERS {
                                    continue;
                                }
                                let bounds = deps
                                    .buffer_manager
                                    .get_uniform_buffer_bounds(true, 0, cb_slot);
                                let desc_off = u64::from(sb.sb_cb_offset) * 4;
                                if let Some(sb_desc) = read_compute_sb_descriptor_bounds(
                                    deps.memory_manager,
                                    bounds,
                                    desc_off,
                                ) {
                                    let va = sb_desc.pack_address();
                                    let (w0, w1, w23) = if va != 0
                                        && deps.memory_manager.is_mapped(va)
                                    {
                                        let a: u32 =
                                            unsafe { deps.memory_manager.read_val(va, false) };
                                        let b: u32 = if deps.memory_manager.is_mapped(va + 4) {
                                            unsafe { deps.memory_manager.read_val(va + 4, false) }
                                        } else {
                                            0
                                        };
                                        let c: u32 = if deps.memory_manager.is_mapped(va + 92) {
                                            unsafe { deps.memory_manager.read_val(va + 92, false) }
                                        } else {
                                            0
                                        };
                                        (a, b, c)
                                    } else {
                                        (0xdead_beef, 0, 0)
                                    };
                                    use std::fmt::Write as _;
                                    let _ = write!(
                                        s,
                                        " s{}=(va={va:#x},sz={:#x},w0={w0:#x},w1={w1:#x},w92={w23:#x})",
                                        sb.slot, sb_desc.size as u32
                                    );
                                }
                            }
                            eprintln!("{s}");
                        }
                    }
                }
            }
            let has_writable_image = cs.bindings.image_bindings.first().is_some_and(|imgs| {
                imgs.iter()
                    .any(|b| b.flags.contains(TextureUsageFlags::IMAGE_STORE))
            });
            let wrote_linear_readback_image = has_tex_or_img
                && has_writable_image
                && (tex_armed_readback
                    || deps
                        .texture_manager
                        .compute()
                        .last_written_images()
                        .iter()
                        .any(|t| t.info().is_linear));
            let wrote_readback_ssbo =
                !hmma_accelerated && deps.buffer_manager.last_compute_commit_wrote_readback();
            if !is_grid_empty
                && should_mark_pending_readback_dispatch(
                    wrote_readback_ssbo,
                    !hmma_accelerated && cs.uses_global_bda_write,
                    wrote_linear_readback_image,
                )
            {
                self.has_pending_writable_dispatch = true;
            }
            if !hmma_accelerated && !is_grid_empty {
                if let Some(ind_range) = indirect_range {
                    pipeline.dispatch_compute_indirect(ind_range);
                } else {
                    pipeline.dispatch_compute(grid_w, grid_h, grid_d);
                }
                if cs.uses_global_bda_write {
                    static BDA_SH_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    static BDA_SH_LOG: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    if *BDA_SH_DIAG.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
                    {
                        let n = BDA_SH_LOG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n < 12 {
                            eprintln!(
                                "[diag-bda-cs] #{n} path=std sh={shader_gpu_va:#x} grid=({grid_w},{grid_h},{grid_d}) w_ssbo={has_writable_ssbo}"
                            );
                        }
                    }
                    deps.context.bump_bda_write_epoch();
                    Self::note_bda_polled_results(deps.context.frame_number());
                } else if has_writable_ssbo {
                    deps.context.bump_gpu_write_epoch();
                }
            }
            if crate::frame_dump::is_active() {
                deps.texture_manager
                    .frame_dump_flush_compute(shader_gpu_va, (grid_w, grid_h, grid_d));
            }
        }
        self.diag.end_stage(DispatchStage::Dispatch);

        let mut had_v3_release = false;
        for idx in 0..3 {
            if let Some(rel) = qmd.v3_release(idx) {
                had_v3_release = true;
                self.release_qmd_v3_semaphore_cached(deps, rel);
            }
        }
        if !had_v3_release
            && self.has_pending_writable_dispatch
            && deps.context.has_pending_readback_sync()
        {
            const STALL_URGENCY_FRAME_WINDOW: u64 = 4;
            let cur_frame = deps.context.frame_number();
            let urgent = crate::memory::buffer::had_recent_compute_readback_stall(
                cur_frame,
                STALL_URGENCY_FRAME_WINDOW,
            );
            self.maybe_sync_readback_on_release(deps.context, urgent);
        }
        self.diag.end_stage(DispatchStage::Release);
    }

    fn dispatch_single_qmd(&mut self, qmd: &ComputeQmd, deps: &mut StateUpdaterDeps<'_, R>)
    where
        R: 'static,
        R::Program: 'static,
    {
        use core::mem::offset_of;
        deps.context.note_guest_barrier(GuestBarrier::Compute);
        self.sync_rebind_generation(deps.buffer_manager);
        let prog_hi = u64::from(
            self.state
                .field::<u32>(offset_of!(ComputeClassState, set_program_region_a))
                & 0x1_FFFF,
        );
        let prog_lo = u64::from(
            self.state
                .field::<u32>(offset_of!(ComputeClassState, set_program_region_b)),
        );
        let program_region = (prog_hi << 32) | prog_lo;
        let shader_gpu_va = program_region.wrapping_add(u64::from(qmd.program_offset() as u32));

        static QMD_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *QMD_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_METHOD_TRACE").is_some()) {
            eprintln!(
                "[compute-qmd] prog_region={program_region:#x} offset={:#x} shader={shader_gpu_va:#x} ver={}.{} rel0={} rel1={} mapped={}",
                qmd.program_offset() as u32,
                qmd.qmd_major_version(),
                qmd.qmd_version(),
                qmd.semaphore_release_enable0(),
                qmd.semaphore_release_enable1(),
                deps.memory_manager.get_mapped_size(shader_gpu_va, 8)
            );
        }

        if invalidates_shader_data_cache(qmd) {
            self.invalidate_shader_data_cache();
        }

        if is_empty_grid(
            qmd.cta_raster_width(),
            qmd.cta_raster_height(),
            qmd.cta_raster_depth(),
        ) {
            // There is nothing to run, but the QMD completes all the same.
            release_qmd_semaphores(qmd, deps);
            return;
        }

        let capabilities = deps.context.capabilities();
        let local_memory_size = qmd
            .shader_local_memory_low_size()
            .saturating_add(qmd.shader_local_memory_high_size());
        let raw_shared_memory_size = qmd.shared_memory_size();
        let shared_memory_size = if raw_shared_memory_size
            > capabilities.maximum_compute_shared_memory_size
            && capabilities.supports_buffer_device_address
        {
            raw_shared_memory_size.min(128 * 1024)
        } else {
            raw_shared_memory_size.min(capabilities.maximum_compute_shared_memory_size)
        };

        self.cp_ubo_slot_cache = [CP_UBO_SLOT_EMPTY; 8];
        self.cp_ubo_slot_buf_gen = [u64::MAX; 8];
        self.cp_ubo_slot_live = [const { None }; 8];
        let mut qmd2_cb_va_sizes = [(0u64, 0u64); TOTAL_CP_UNIFORM_BUFFERS];
        bind_constant_buffers(&mut self.cp_ubo_bound_mask, deps, |index| {
            qmd.constant_buffer_valid(index).then(|| {
                let gpu_va = u64::from(qmd.constant_buffer_addr_lower(index) as u32)
                    | (u64::from(qmd.constant_buffer_addr_upper(index) as u32) << 32);
                let sz = u64::from(qmd.constant_buffer_size(index) as u32);
                qmd2_cb_va_sizes[index] = (gpu_va, sz);
                (gpu_va, sz)
            })
        });

        let read_u32 = |off: usize| self.state.field::<u32>(off);
        let sampler_pool_gpu_va =
            (u64::from(read_u32(offset_of!(ComputeClassState, set_tex_sampler_pool_a)) & 0x1_FFFF)
                << 32)
                | u64::from(read_u32(offset_of!(
                    ComputeClassState,
                    set_tex_sampler_pool_b
                )));
        let texture_pool_gpu_va =
            (u64::from(read_u32(offset_of!(ComputeClassState, set_tex_header_pool_a)) & 0x1_FFFF)
                << 32)
                | u64::from(read_u32(offset_of!(
                    ComputeClassState,
                    set_tex_header_pool_b
                )));
        let sampler_pool_maximum_id =
            (read_u32(offset_of!(ComputeClassState, set_tex_sampler_pool_c)) & 0xF_FFFF) as i32;
        let texture_pool_maximum_id =
            (read_u32(offset_of!(ComputeClassState, set_tex_header_pool_c)) & 0x3F_FFFF) as i32;
        let raw_tbi = (read_u32(offset_of!(ComputeClassState, set_bindless_texture)) & 0x7) as i32;
        let texture_buffer_index = if qmd.qmd_major_version() >= 3 && raw_tbi == 0 {
            2
        } else {
            raw_tbi
        };

        let pool_state = GpuChannelPoolState::new(
            texture_pool_gpu_va,
            texture_pool_maximum_id,
            texture_buffer_index,
        );
        let mut compute_state = GpuChannelComputeState::new(
            qmd.cta_thread_dimension0(),
            qmd.cta_thread_dimension1(),
            qmd.cta_thread_dimension2(),
            local_memory_size,
            shared_memory_size,
            deps.buffer_manager.has_unaligned_storage_buffers(),
        );

        if !self.is_shader_va_mapped(deps.memory_manager, shader_gpu_va) {
            return;
        }
        let code_accessor = ShaderCodeAccessor::new_lazy(deps.memory_manager, shader_gpu_va);

        let is_ampere_qmd = qmd.qmd_major_version() >= 3;
        let mut cs = {
            let bm: &crate::memory::BufferManager = deps.buffer_manager;
            let cb_use_mask =
                |_is_compute: bool, _stage: usize| bm.get_compute_uniform_buffer_use_mask();
            deps.shader_cache.get_compute_shader(
                &code_accessor,
                &pool_state,
                &compute_state,
                shader_gpu_va,
                sampler_pool_maximum_id,
                capabilities,
                bm,
                deps.memory_manager,
                &cb_use_mask,
                is_ampere_qmd,
            )
        };

        let pipeline = deps.context.renderer().pipeline();
        if let Some(host_program) = cs.host_program.as_any().downcast_ref::<R::Program>() {
            pipeline.set_program(host_program);
        }

        if let Some(Some(stage0)) = cs.shaders.first() {
            if let Some(ref info) = stage0.info {
                if !info.s_buffers.is_empty() {
                    self.cp_ssbo_cache_buf_gen = u64::MAX;
                    self.clear_sb_snap_ways();
                    for sb in &info.s_buffers {
                        let bounds = deps.buffer_manager.get_uniform_buffer_bounds(
                            true,
                            0,
                            usize::from(sb.sb_cb_slot),
                        );
                        let desc_off = u64::from(sb.sb_cb_offset) * 4;
                        let Some(sb_desc) = read_compute_sb_descriptor_bounds(
                            deps.memory_manager,
                            bounds,
                            desc_off,
                        ) else {
                            continue;
                        };
                        let sb_va = sb_desc.pack_address();
                        let size = if usize::from(sb.sb_cb_slot) == DRIVER_RESERVED_UNIFORM_BUFFER {
                            u64::from(sb_desc.size as u32)
                        } else {
                            self.mapped_sizes.get_mapped_size(
                                deps.memory_manager,
                                sb_va,
                                MAX_UNKNOWN_STORAGE_SIZE,
                            )
                        };
                        deps.buffer_manager.set_compute_storage_buffer(
                            deps.buffer_cache,
                            deps.memory_manager,
                            capabilities,
                            usize::from(sb.slot),
                            sb_va,
                            size,
                            sb.flags,
                        );
                    }
                }
            }
        }

        if deps.buffer_manager.has_unaligned_storage_buffers()
            != compute_state.has_unaligned_storage_buffer
        {
            compute_state = GpuChannelComputeState::new(
                qmd.cta_thread_dimension0(),
                qmd.cta_thread_dimension1(),
                qmd.cta_thread_dimension2(),
                local_memory_size,
                shared_memory_size,
                deps.buffer_manager.has_unaligned_storage_buffers(),
            );
            let bm: &crate::memory::BufferManager = deps.buffer_manager;
            let cb_use_mask =
                |_is_compute: bool, _stage: usize| bm.get_compute_uniform_buffer_use_mask();
            cs = deps.shader_cache.get_compute_shader(
                &code_accessor,
                &pool_state,
                &compute_state,
                shader_gpu_va,
                sampler_pool_maximum_id,
                capabilities,
                bm,
                deps.memory_manager,
                &cb_use_mask,
                is_ampere_qmd,
            );
            if let Some(host_program) = cs.host_program.as_any().downcast_ref::<R::Program>() {
                pipeline.set_program(host_program);
            }
        }

        deps.buffer_manager
            .set_compute_program_buffer_bindings_with_sizes(&cs, cs.host_program.ubo_used_sizes());
        let has_tex_or_img = cs
            .bindings
            .texture_bindings
            .first()
            .is_some_and(|v| !v.is_empty())
            || cs
                .bindings
                .image_bindings
                .first()
                .is_some_and(|v| !v.is_empty());
        let mut tex_armed_readback = false;
        if has_tex_or_img {
            let samp_key = (
                sampler_pool_gpu_va,
                sampler_pool_maximum_id,
                qmd.sampler_index(),
            );
            if self.last_cp_sampler_pool != Some(samp_key) {
                self.last_cp_sampler_pool = Some(samp_key);
                deps.texture_manager.set_compute_sampler_pool(
                    sampler_pool_gpu_va,
                    sampler_pool_maximum_id,
                    samp_key.2,
                );
            }
            let tex_key = (texture_pool_gpu_va, texture_pool_maximum_id);
            if self.last_cp_texture_pool != Some(tex_key) {
                self.last_cp_texture_pool = Some(tex_key);
                deps.texture_manager
                    .set_compute_texture_pool(texture_pool_gpu_va, texture_pool_maximum_id);
            }
            let tbi_changed = self.last_cp_tbi != Some(texture_buffer_index);
            if tbi_changed {
                self.last_cp_tbi = Some(texture_buffer_index);
                deps.texture_manager
                    .set_compute_texture_buffer_index(texture_buffer_index);
            }
            let mgr_has_bindings = deps.texture_manager.compute().binding_count(0) > 0
                || deps.texture_manager.compute().image_binding_count(0) > 0;
            let same_tex_prog = mgr_has_bindings
                && self.last_cp_tex_program.as_ref().is_some_and(|prev| {
                    prev.strong_count() > 0 && std::ptr::eq(prev.as_ptr(), Arc::as_ptr(&cs))
                });
            if !same_tex_prog {
                self.last_cp_tex_program = Some(Arc::downgrade(&cs));
                let (tex_arc, img_arc) = self.get_or_cache_compute_bindings(&cs);
                deps.texture_manager
                    .set_compute_bindings_arc(tex_arc, img_arc);
            }
            if !same_tex_prog || tbi_changed {
                let (tex_mask, img_mask) =
                    compute_tex_and_img_cb_slot_masks(&cs, texture_buffer_index);
                self.last_cp_tex_cb_mask = tex_mask;
                self.last_cp_img_cb_mask = img_mask;
            }
            let (backing_host, cpu_remap_gen) =
                self.backing_host_and_remap(deps.memory_manager, deps.physical_memory);
            self.cp_cbuf_page_cache.prepare_with_remap_gen(
                deps.buffer_manager,
                deps.memory_manager.id(),
                cpu_remap_gen,
                backing_host,
            );
            let had_pending_rb_before_tex = deps.context.has_pending_readback_sync();
            deps.texture_manager
                .set_compute_image_track_mode(self.compute_image_track_mode(false, true));
            self.cp_cbuf_page_cache.set_slot_va_sizes(&qmd2_cb_va_sizes);
            commit_compute_textures(
                deps,
                &cs,
                self.last_cp_tex_cb_mask,
                self.last_cp_img_cb_mask,
                backing_host,
                &mut self.cp_cbuf_page_cache,
            );
            tex_armed_readback =
                !had_pending_rb_before_tex && deps.context.has_pending_readback_sync();
        }

        if cs.uses_global_bda && deps.context.capabilities().supports_buffer_device_address {
            let sequence = deps
                .guest_writes
                .prepare_bda_sync(deps.context, deps.buffer_cache);
            let bda_key = BdaSyncKey::capture(deps);
            let cur_unoverlaid_gen =
                crate::memory::bda_page_table::bda_unoverlaid_gen_for_mm(deps.memory_manager.id());
            let all_buffers_overlaid =
                self.last_bda_writes_raw && self.last_bda_unoverlaid_gen == cur_unoverlaid_gen;
            let write_overlay_ok = !cs.uses_global_bda_write || all_buffers_overlaid;
            let page_table_clean = self.last_bda_l1_addr != 0
                && write_overlay_ok
                && self
                    .last_bda_sync_key
                    .is_some_and(|prev| prev.matches(bda_key, all_buffers_overlaid));
            if page_table_clean {
                if self.bda_l1_needs_rebind
                    || deps.support_buffer_updater.bda_page_table_address() != self.last_bda_l1_addr
                {
                    deps.support_buffer_updater
                        .set_bda_page_table_address(self.last_bda_l1_addr);
                    self.bda_l1_needs_rebind = false;
                }
                if deps.buffer_cache.has_pending_bda_sync(sequence) {
                    deps.buffer_cache.synchronize_bda_buffers(sequence);
                }
            } else {
                deps.support_buffer_updater.sync_bda_page_table(
                    deps.context.renderer(),
                    deps.buffer_cache,
                    deps.texture_cache,
                    deps.memory_manager,
                    sequence,
                    cs.uses_global_bda_write,
                );
                let l1_addr = deps.support_buffer_updater.bda_page_table_address();
                self.last_bda_l1_addr = l1_addr;
                self.bda_l1_needs_rebind = false;
                if l1_addr == 0 {
                    self.last_bda_sync_key = None;
                    self.last_bda_writes_raw = false;
                } else {
                    self.last_bda_sync_key = Some(BdaSyncKey::capture(deps));
                    let after_unoverlaid_gen =
                        crate::memory::bda_page_table::bda_unoverlaid_gen_for_mm(
                            deps.memory_manager.id(),
                        );
                    if cs.uses_global_bda_write {
                        self.last_bda_writes_raw = true;
                        self.last_bda_unoverlaid_gen = after_unoverlaid_gen;
                    } else if !(self.last_bda_writes_raw
                        && self.last_bda_unoverlaid_gen == after_unoverlaid_gen)
                    {
                        self.last_bda_writes_raw = false;
                    }
                }
            }
        }
        let shader_scratch_stride = cs.host_program.shared_mem_scratch_stride_bytes();
        if (shader_scratch_stride > 0
            || shared_memory_size > capabilities.maximum_compute_shared_memory_size)
            && capabilities.supports_buffer_device_address
        {
            let stride = shader_scratch_stride
                .max((u64::from(shared_memory_size as u32) + 15) & !15)
                .max(16);
            let total_wgs = u64::from(qmd.cta_raster_width().max(1) as u32)
                .saturating_mul(u64::from(qmd.cta_raster_height().max(1) as u32))
                .saturating_mul(u64::from(qmd.cta_raster_depth().max(1) as u32));
            deps.support_buffer_updater.ensure_shared_mem_scratch(
                deps.context.renderer(),
                total_wgs,
                stride,
            );
        }
        let has_writable_ssbo = cs.compute_has_writable_ssbo;
        deps.buffer_manager.commit_compute_bindings(
            deps.context.renderer(),
            deps.buffer_cache,
            deps.support_buffer_updater,
            has_writable_ssbo || cs.uses_global_bda_write,
        );
        let has_writable_image = cs.bindings.image_bindings.first().is_some_and(|imgs| {
            imgs.iter()
                .any(|b| b.flags.contains(TextureUsageFlags::IMAGE_STORE))
        });
        let wrote_linear_readback_image = has_tex_or_img
            && has_writable_image
            && (tex_armed_readback
                || deps
                    .texture_manager
                    .compute()
                    .last_written_images()
                    .iter()
                    .any(|t| t.info().is_linear));
        if should_mark_pending_readback_dispatch(
            deps.buffer_manager.last_compute_commit_wrote_readback(),
            cs.uses_global_bda_write,
            wrote_linear_readback_image,
        ) {
            self.has_pending_writable_dispatch = true;
        }

        if crate::frame_dump::is_active() {
            deps.texture_manager.frame_dump_flush_gfx();
        }
        pipeline.dispatch_compute(
            qmd.cta_raster_width(),
            qmd.cta_raster_height(),
            qmd.cta_raster_depth(),
        );
        if cs.uses_global_bda_write {
            static BDA_SH_DIAG2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static BDA_SH_LOG2: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if *BDA_SH_DIAG2.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some()) {
                let n = BDA_SH_LOG2.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 12 {
                    eprintln!(
                        "[diag-bda-cs] #{n} path=amp sh={shader_gpu_va:#x} grid=({},{},{}) w_ssbo={has_writable_ssbo}",
                        qmd.cta_raster_width(),
                        qmd.cta_raster_height(),
                        qmd.cta_raster_depth(),
                    );
                }
            }
            deps.context.bump_bda_write_epoch();
            Self::note_bda_polled_results(deps.context.frame_number());
        } else if has_writable_ssbo {
            deps.context.bump_gpu_write_epoch();
        }
        if crate::frame_dump::is_active() {
            pipeline.barrier();
            deps.texture_manager.frame_dump_flush_compute(
                shader_gpu_va,
                (
                    qmd.cta_raster_width(),
                    qmd.cta_raster_height(),
                    qmd.cta_raster_depth(),
                ),
            );
        }

        release_qmd_semaphores(qmd, deps);
        if self.has_pending_writable_dispatch && deps.context.has_pending_readback_sync() {
            const STALL_URGENCY_FRAME_WINDOW: u64 = 4;
            let cur_frame = deps.context.frame_number();
            let urgent = crate::memory::buffer::had_recent_compute_readback_stall(
                cur_frame,
                STALL_URGENCY_FRAME_WINDOW,
            );
            self.maybe_sync_readback_on_release(deps.context, urgent);
        }
    }
}

/// Whether a dispatch of `width * height * depth` workgroups has none at all.
const fn is_empty_grid(width: i32, height: i32, depth: i32) -> bool {
    width <= 0 || height <= 0 || depth <= 0
}

/// Emits the completion semaphores (Release0 / Release1) of a Maxwell QMD.
fn release_qmd_semaphores<R: Renderer>(qmd: &ComputeQmd, deps: &StateUpdaterDeps<'_, R>) {
    if qmd.semaphore_release_enable0() {
        let addr = u64::from(qmd.release0_address_lower() as u32)
            | (u64::from((qmd.release0_address_upper() as u32) & 0x1_FFFF) << 32);
        release_qmd_semaphore(
            deps.context,
            deps.memory_manager,
            deps.guest_writes,
            addr,
            qmd.release0_payload(),
            qmd.release0_structure_size(),
            qmd.release0_reduction_enable(),
            qmd.release0_reduction_op(),
            qmd.release0_reduction_format(),
        );
    }
    if qmd.semaphore_release_enable1() {
        let addr = u64::from(qmd.release1_address_lower() as u32)
            | (u64::from((qmd.release1_address_upper() as u32) & 0x1_FFFF) << 32);
        release_qmd_semaphore(
            deps.context,
            deps.memory_manager,
            deps.guest_writes,
            addr,
            qmd.release1_payload(),
            qmd.release1_structure_size(),
            qmd.release1_reduction_enable(),
            qmd.release1_reduction_op(),
            qmd.release1_reduction_format(),
        );
    }
}

/// Assigns the constant buffers of a QMD. `get` returns the address and size of
/// each slot that the QMD has a valid buffer for.
///
/// Disabled slots are unbound, so that stale bindings from a prior dispatch
/// cannot bleed into the new compute kernel. `bound_mask` keeps track of those
/// that are left to unbind.
fn bind_constant_buffers<R: Renderer>(
    bound_mask: &mut u32,
    deps: &mut StateUpdaterDeps<'_, R>,
    mut get: impl FnMut(usize) -> Option<(u64, u64)>,
) {
    for index in 0..TOTAL_CP_UNIFORM_BUFFERS {
        let bit = 1u32 << index;
        let (gpu_va, size) = if let Some(range) = get(index) {
            *bound_mask |= bit;
            range
        } else if *bound_mask & bit != 0 {
            *bound_mask &= !bit;
            (0, 0)
        } else {
            continue;
        };
        deps.buffer_manager.set_compute_uniform_buffer(
            deps.buffer_cache,
            deps.memory_manager,
            index,
            gpu_va,
            size,
        );
    }
}

/// Combines two CB slot masks while preserving the `u32::MAX` fallback sentinel.
#[inline]
const fn union_cb_slot_mask(a: u32, b: u32) -> u32 {
    if a == u32::MAX || b == u32::MAX {
        u32::MAX
    } else {
        a | b
    }
}

/// Collects the bitmask of compute constant-buffer slots referenced by
/// single-slot non-sampler-only `bindings` (`array_length <= 1 && !is_sampler_only`,
/// matching graphics' `compute_graphics_tex_cb_slot_masks`), or `u32::MAX` if
/// any handle falls outside `0..TOTAL_CP_UNIFORM_BUFFERS` or lacks computed-handle
/// metadata.
fn collect_bindings_cb_slot_mask(
    bindings: &[crate::image::TextureBindingInfo],
    stage_info: Option<&ryujinx_graphics_shader::program::ShaderProgramInfo>,
    texture_buffer_index: i32,
) -> u32 {
    collect_bindings_cb_slot_mask_filtered(bindings, stage_info, texture_buffer_index, true)
}

/// Inner helper collecting CB slots for either single non-sampler-only bindings
/// (`singles_only == true`) or bindless array / sampler-only bindings
/// (`singles_only == false`) so `used_cb_mask` still binds CBs needed by arrays.
fn collect_bindings_cb_slot_mask_filtered(
    bindings: &[crate::image::TextureBindingInfo],
    stage_info: Option<&ryujinx_graphics_shader::program::ShaderProgramInfo>,
    texture_buffer_index: i32,
    singles_only: bool,
) -> u32 {
    let mut mask = 0u32;
    for info in bindings {
        let is_extra = info.array_length > 1 || info.is_sampler_only;
        if singles_only == is_extra {
            continue;
        }
        let (tex_off, _, handle_type) = texture_handle::unpack_offsets(info.handle);
        match handle_type {
            TextureHandleType::Direct => {}
            TextureHandleType::Computed => {
                let Some(expr) = stage_info.and_then(|si| si.handle_expr(tex_off)) else {
                    return u32::MAX;
                };
                for slot in expr.cbuf_slots() {
                    if usize::from(slot) < TOTAL_CP_UNIFORM_BUFFERS {
                        mask |= 1u32 << slot;
                    } else {
                        return u32::MAX;
                    }
                }
            }
            TextureHandleType::CombinedSampler
            | TextureHandleType::SeparateConstantSamplerHandle => {
                let (tex_slot, _) =
                    texture_handle::unpack_slots(info.cbuf_slot, texture_buffer_index);
                if let Ok(slot) = usize::try_from(tex_slot) {
                    if slot < TOTAL_CP_UNIFORM_BUFFERS {
                        mask |= 1u32 << slot;
                    } else {
                        return u32::MAX;
                    }
                }
            }
            TextureHandleType::SeparateSamplerHandle | TextureHandleType::SeparateSamplerId => {
                let slots: [i32; 2] =
                    texture_handle::unpack_slots(info.cbuf_slot, texture_buffer_index).into();
                for raw_slot in slots {
                    if let Ok(slot) = usize::try_from(raw_slot) {
                        if slot < TOTAL_CP_UNIFORM_BUFFERS {
                            mask |= 1u32 << slot;
                        } else {
                            return u32::MAX;
                        }
                    }
                }
            }
        }
    }
    mask
}

/// Collects CB slots referenced by bindless arrays (`array_length > 1`) or
/// `is_sampler_only` bindings so lazy `QMDv3` CB binding still binds them
/// without polluting single-slot settled CB stamps.
fn compute_extra_tex_and_img_cb_slot_mask(
    program: &CachedShaderProgram,
    texture_buffer_index: i32,
) -> u32 {
    let stage_info = program
        .shaders
        .first()
        .and_then(Option::as_ref)
        .and_then(|stage| stage.info.as_ref());
    let tex_extra = program.bindings.texture_bindings.first().map_or(0, |v| {
        collect_bindings_cb_slot_mask_filtered(v, stage_info, texture_buffer_index, false)
    });
    let img_extra = program.bindings.image_bindings.first().map_or(0, |v| {
        collect_bindings_cb_slot_mask_filtered(v, stage_info, texture_buffer_index, false)
    });
    union_cb_slot_mask(tex_extra, img_extra)
}

/// Collects separate `(tex_cb_mask, img_cb_mask)` bitmasks of compute
/// constant-buffer slots referenced by `program`'s texture/sampler handles and
/// storage-image handles respectively (`u32::MAX` falls back to the global UBO
/// generation for that kind).
fn compute_tex_and_img_cb_slot_masks(
    program: &CachedShaderProgram,
    texture_buffer_index: i32,
) -> (u32, u32) {
    let stage_info = program
        .shaders
        .first()
        .and_then(Option::as_ref)
        .and_then(|stage| stage.info.as_ref());
    let tex_mask = program.bindings.texture_bindings.first().map_or(0, |v| {
        collect_bindings_cb_slot_mask(v, stage_info, texture_buffer_index)
    });
    let img_mask = program.bindings.image_bindings.first().map_or(0, |v| {
        collect_bindings_cb_slot_mask(v, stage_info, texture_buffer_index)
    });
    (tex_mask, img_mask)
}

/// Computes the 8-bit bitmask of `QMDv3` constant buffer slots (`0..8`)
/// referenced by `program` across its UBO bindings, storage-buffer descriptors,
/// and texture/image handles.
///
/// Conservatively returns `0xFF` when either handle mask is `u32::MAX` or stage
/// metadata is missing so no shader can ever read an unbound CB slot.
fn compute_qmd_v3_used_cb_mask(
    program: &CachedShaderProgram,
    tex_cb_mask: u32,
    img_cb_mask: u32,
) -> u8 {
    if tex_cb_mask == u32::MAX || img_cb_mask == u32::MAX {
        return 0xFF;
    }
    let Some(Some(stage0)) = program.shaders.first() else {
        return 0xFF;
    };
    let Some(ref info) = stage0.info else {
        return 0xFF;
    };
    let mut mask = ((tex_cb_mask | img_cb_mask) & 0xFF) as u8;
    if let Some(ubo_bindings) = program.bindings.constant_buffer_bindings.first() {
        for desc in ubo_bindings {
            let slot = usize::from(desc.slot);
            if slot < 8 {
                mask |= 1u8 << slot;
            }
        }
    }
    for sb in &info.s_buffers {
        let slot = usize::from(sb.sb_cb_slot);
        if slot < 8 {
            mask |= 1u8 << slot;
        }
    }
    mask
}

/// Commits the texture and image bindings of the compute shader about to run.
///
/// Callers must have already synchronized `page_cache` via
/// [`PersistentComputeCbufPageCache::prepare_with_remap_gen`] for the current
/// dispatch.
#[allow(clippy::too_many_arguments)]
fn commit_compute_textures<R: Renderer + 'static>(
    deps: &mut StateUpdaterDeps<'_, R>,
    program: &CachedShaderProgram,
    tex_cb_slot_mask: u32,
    img_cb_slot_mask: u32,
    backing_host: Option<(usize, usize)>,
    page_cache: &mut PersistentComputeCbufPageCache,
) {
    let reader = ComputeCbufReader::new_with_cache(
        deps.buffer_manager,
        deps.memory_manager,
        &program.shaders,
        tex_cb_slot_mask,
        img_cb_slot_mask,
        backing_host,
        page_cache,
    );
    let _ = deps.texture_manager.commit_compute_bindings(
        deps.context.renderer(),
        reader,
        deps.memory_manager,
        deps.physical_memory,
        deps.texture_pool_cache,
        deps.sampler_pool_cache,
        deps.texture_cache,
        Some(deps.buffer_cache),
        &program.specialization_state,
        Some(deps.support_buffer_updater),
    );
}

/// Guest page size used for direct linear-DRAM constant-buffer reads.
const COMPUTE_CBUF_PAGE_SIZE: u64 = 4096;
/// Number of persistent host-mapped 4 KiB page slots cached across compute
/// dispatches in [`PersistentComputeCbufPageCache`].
const COMPUTE_CBUF_PERSISTENT_SLOTS: usize = 8;
/// Sentinel `cbuf_slot` tag for an empty [`PersistentComputeCbufPage`] entry.
const EMPTY_COMPUTE_CBUF_TAG: u16 = u16::MAX;
/// Backing-host query state: not yet queried from `PhysicalMemoryOps`.
#[cfg(test)]
const COMPUTE_BACKING_UNQUERIED: u8 = 0;
/// Backing-host query state: linear DRAM backing view is available.
const COMPUTE_BACKING_AVAILABLE: u8 = 1;
/// Backing-host query state: no linear DRAM backing view; fall back to `read`.
const COMPUTE_BACKING_UNAVAILABLE: u8 = 2;

/// Single 4 KiB host-mapped page window for one compute constant buffer slot,
/// stamped with `BufferManager::compute_uniform_slot_generation(slot)` so it
/// stays valid across repeated compute dispatches until that slot rebinds or
/// guest CPU memory remaps.
#[derive(Clone, Copy)]
struct PersistentComputeCbufPage {
    /// Compute constant buffer slot index (`0..TOTAL_CP_UNIFORM_BUFFERS`), or
    /// [`EMPTY_COMPUTE_CBUF_TAG`].
    tag: u16,
    /// Maximum byte delta (`slice_len - 4`) readable as a 4-byte word from
    /// `host_addr`. Only populated when `slice_len >= 4`.
    max_delta: u32,
    /// `BufferManager::compute_uniform_slot_generation(slot)` at resolution time.
    slot_gen: u64,
    /// Constant-buffer byte offset corresponding to `host_addr`.
    cbuf_min_off: u64,
    /// Host address into the unprotected RW linear DRAM backing view.
    host_addr: usize,
}

impl PersistentComputeCbufPage {
    const EMPTY: Self = Self {
        tag: EMPTY_COMPUTE_CBUF_TAG,
        max_delta: 0,
        slot_gen: 0,
        cbuf_min_off: 0,
        host_addr: 0,
    };
}

/// Number of 2-way sets in [`PersistentComputeCbufPageCache::tlb`]
/// (`64 sets x 2 ways = 128` entries, `2 KiB`; both ways fit in one 32-byte
/// half-cache-line to prevent direct-mapped thrashing between SSBO descriptor
/// reads and texture/image handle reads).
const COMPUTE_CBUF_BACKING_TLB_SETS: usize = 64;
const COMPUTE_CBUF_BACKING_TLB_WAYS: usize = 2;

const _: () = assert!(COMPUTE_CBUF_BACKING_TLB_SETS == 64);
const _: () = assert!(COMPUTE_CBUF_BACKING_TLB_WAYS == 2);

#[inline]
const fn compute_cbuf_backing_tlb_set(cpu_va_page: u64) -> usize {
    (((cpu_va_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 58) as usize
}

/// Number of direct-mapped contiguous multi-page VA span entries in
/// [`PersistentComputeCbufPageCache::multi_page_spans`].
const COMPUTE_CBUF_MULTI_PAGE_SPAN_LEN: usize = 256;
/// Number of MRU `slot_gen`-independent contiguous linear-DRAM backing spans in
/// [`PersistentComputeCbufPageCache::linear_spans`] for dynamic ring-buffer compute CBs.
const COMPUTE_CBUF_LINEAR_SPAN_WAYS: usize = 32;

#[inline]
const fn compute_cbuf_multi_page_span_slot(first_va_page: u64) -> usize {
    const { assert!(COMPUTE_CBUF_MULTI_PAGE_SPAN_LEN == 256) };
    (((first_va_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize
}

/// Verified contiguous linear-DRAM CPU-VA backing span `[va_start, va_end)` ->
/// `[host_base, host_base + (va_end - va_start))` valid for
/// [`PersistentComputeCbufPageCache::cpu_remap_gen`], automatically coalesced as
/// dynamic ring-buffer compute CBs advance across consecutive 4 KiB pages.
#[derive(Clone, Copy)]
struct ComputeLinearCbufSpan {
    va_start: u64,
    va_end: u64,
    host_base: usize,
}

impl ComputeLinearCbufSpan {
    const EMPTY: Self = Self {
        va_start: 0,
        va_end: 0,
        host_base: 0,
    };
}

/// Number of direct-mapped GPU-VA linear-DRAM arena ways cached per compute
/// constant-buffer slot in [`PersistentComputeCbufPageCache::direct_arenas`].
const COMPUTE_DIRECT_ARENA_WAYS: usize = 2;

/// Direct GPU-VA -> linear host DRAM arena mapping `[va_base, va_end)` ->
/// `[host_base, host_base + (va_end - va_base))` valid at GPU page-table
/// `remap_gen` (and `PersistentComputeCbufPageCache::cpu_remap_gen`), letting
/// `ComputeCbufReader::single_cb_host_window` resolve bump-pointer and
/// alternating 2-arena compute CB slots in O(1) with zero `MultiRange` or
/// `linear_spans` scans.
#[derive(Clone, Copy)]
struct ComputeDirectCbufArena {
    va_base: u64,
    va_end: u64,
    host_base: usize,
    remap_gen: u64,
}

impl ComputeDirectCbufArena {
    const EMPTY: Self = Self {
        va_base: 0,
        va_end: 0,
        host_base: 0,
        remap_gen: 0,
    };
}

/// 1-entry direct-mapped linear-DRAM arena MRU checked ahead of the 8-slot
/// page cache and 32-way `linear_spans` in `ComputeCbufReader::single_cb_host_window`.
#[derive(Clone, Copy)]
struct ComputeArenaMru {
    va_base: u64,
    va_end: u64,
    host_base: usize,
    remap_gen: u64,
}

impl ComputeArenaMru {
    const EMPTY: Self = Self {
        va_base: 0,
        va_end: 0,
        host_base: 0,
        remap_gen: 0,
    };
}

/// Verified contiguous multi-page linear-DRAM backing span
/// `[first_va_page, first_va_page + num_pages * COMPUTE_CBUF_PAGE_SIZE)`, keyed
/// by `(first_va_page, num_pages, remap_gen)`.
#[derive(Clone, Copy)]
struct ComputeMultiPageSpanEntry {
    first_va_page: u64,
    remap_gen: u64,
    first_page_host_addr: usize,
    num_pages: u8,
}

impl ComputeMultiPageSpanEntry {
    const EMPTY: Self = Self {
        first_va_page: u64::MAX,
        remap_gen: 0,
        first_page_host_addr: 0,
        num_pages: 0,
    };
}

/// Page-keyed `(cpu_va_page -> page_host_addr)` TLB entry valid for
/// [`PersistentComputeCbufPageCache::cpu_remap_gen`].
#[derive(Clone, Copy)]
struct ComputeCbufBackingTlbEntry {
    cpu_va_page: u64,
    page_host_addr: usize,
}

impl ComputeCbufBackingTlbEntry {
    const EMPTY: Self = Self {
        cpu_va_page: u64::MAX,
        page_host_addr: 0,
    };
}

#[inline]
fn lookup_compute_linear_span_cells(
    spans: &[std::cell::Cell<ComputeLinearCbufSpan>],
    cpu_va_start: u64,
    cpu_va_end: u64,
) -> usize {
    let s0 = spans[0].get();
    if s0.host_base != 0 && cpu_va_start >= s0.va_start && cpu_va_end <= s0.va_end {
        return s0
            .host_base
            .wrapping_add((cpu_va_start - s0.va_start) as usize);
    }
    for i in 1..spans.len() {
        let s = spans[i].get();
        if s.host_base == 0 {
            break;
        }
        if cpu_va_start >= s.va_start && cpu_va_end <= s.va_end {
            let mut prev = s;
            for cell in &spans[..=i] {
                prev = cell.replace(prev);
            }
            return s
                .host_base
                .wrapping_add((cpu_va_start - s.va_start) as usize);
        }
    }
    0
}

#[inline]
fn record_compute_linear_span_cells(
    spans: &[std::cell::Cell<ComputeLinearCbufSpan>],
    va_start: u64,
    byte_len: u64,
    host_base: usize,
) {
    if host_base == 0 || byte_len == 0 {
        return;
    }
    let Some(va_end) = va_start.checked_add(byte_len) else {
        return;
    };
    let mut merged_idx: Option<usize> = None;
    let mut merged_span = ComputeLinearCbufSpan {
        va_start,
        va_end,
        host_base,
    };
    let mut i = 0usize;
    while i < spans.len() {
        let s = spans[i].get();
        if s.host_base == 0 {
            if merged_idx.is_none() {
                spans[i].set(merged_span);
                if i != 0 {
                    let mut prev = merged_span;
                    for c in &spans[..=i] {
                        prev = c.replace(prev);
                    }
                }
                return;
            }
            break;
        }
        if merged_idx.is_none() && va_start >= s.va_start && va_end <= s.va_end {
            return;
        }
        let s_len = (s.va_end - s.va_start) as usize;
        let cur_len = (merged_span.va_end - merged_span.va_start) as usize;
        let extends_right = s.va_end == merged_span.va_start
            && s.host_base.wrapping_add(s_len) == merged_span.host_base;
        let extends_left = merged_span.va_end == s.va_start
            && merged_span.host_base.wrapping_add(cur_len) == s.host_base;
        let overlaps_linear = merged_span.va_start <= s.va_end
            && s.va_start <= merged_span.va_end
            && if merged_span.va_start >= s.va_start {
                s.host_base
                    .wrapping_add((merged_span.va_start - s.va_start) as usize)
                    == merged_span.host_base
            } else {
                merged_span
                    .host_base
                    .wrapping_add((s.va_start - merged_span.va_start) as usize)
                    == s.host_base
            };
        if extends_right || extends_left || overlaps_linear {
            let new_start = s.va_start.min(merged_span.va_start);
            let new_end = s.va_end.max(merged_span.va_end);
            let new_host = if s.va_start <= merged_span.va_start {
                s.host_base
            } else {
                merged_span.host_base
            };
            merged_span = ComputeLinearCbufSpan {
                va_start: new_start,
                va_end: new_end,
                host_base: new_host,
            };
            if let Some(first_i) = merged_idx {
                spans[first_i].set(merged_span);
                let mut j = i;
                while j + 1 < spans.len() {
                    let next = spans[j + 1].get();
                    spans[j].set(next);
                    if next.host_base == 0 {
                        break;
                    }
                    j += 1;
                }
                if j + 1 == spans.len() {
                    spans[j].set(ComputeLinearCbufSpan::EMPTY);
                }
                continue;
            }
            spans[i].set(merged_span);
            merged_idx = Some(i);
        }
        i += 1;
    }
    if let Some(idx) = merged_idx {
        if idx != 0 {
            let mut prev = merged_span;
            for c in &spans[..=idx] {
                prev = c.replace(prev);
            }
        }
        return;
    }
    let mut prev = merged_span;
    for c in spans {
        prev = c.replace(prev);
    }
}

/// Persistent 8-slot host-mapped 4 KiB page cache + 128-entry 2-way
/// `CbufBackingTlb` (`2 KiB`) + 256-entry `multi_page_spans` + 32-way coalesced
/// `slot_gen`-independent `linear_spans` owned by [`ComputeClass`] and borrowed
/// into [`ComputeCbufReader`] (and `QMDv3` SSBO descriptor reads) per dispatch,
/// keyed by `(compute_uniform_slot_generation(slot), cpu_remap_gen)`.
struct PersistentComputeCbufPageCache {
    mm_id: u64,
    bm_ptr: usize,
    backing_base: usize,
    backing_size: usize,
    cpu_remap_gen: u64,
    entries: [PersistentComputeCbufPage; COMPUTE_CBUF_PERSISTENT_SLOTS],
    tlb: [[ComputeCbufBackingTlbEntry; COMPUTE_CBUF_BACKING_TLB_WAYS];
        COMPUTE_CBUF_BACKING_TLB_SETS],
    multi_page_spans: Box<[ComputeMultiPageSpanEntry; COMPUTE_CBUF_MULTI_PAGE_SPAN_LEN]>,
    linear_spans: [ComputeLinearCbufSpan; COMPUTE_CBUF_LINEAR_SPAN_WAYS],
    arena_mru: ComputeArenaMru,
    direct_arenas: [[ComputeDirectCbufArena; COMPUTE_DIRECT_ARENA_WAYS]; TOTAL_CP_UNIFORM_BUFFERS],
    slot_va_sizes: [(u64, u64); TOTAL_CP_UNIFORM_BUFFERS],
    slot_va_sizes_valid: bool,
    next_evict: u8,
}

impl PersistentComputeCbufPageCache {
    fn new() -> Self {
        Self {
            mm_id: 0,
            bm_ptr: 0,
            backing_base: 0,
            backing_size: 0,
            cpu_remap_gen: 0,
            entries: [PersistentComputeCbufPage::EMPTY; COMPUTE_CBUF_PERSISTENT_SLOTS],
            tlb: [[ComputeCbufBackingTlbEntry::EMPTY; COMPUTE_CBUF_BACKING_TLB_WAYS];
                COMPUTE_CBUF_BACKING_TLB_SETS],
            multi_page_spans: Box::new(
                [ComputeMultiPageSpanEntry::EMPTY; COMPUTE_CBUF_MULTI_PAGE_SPAN_LEN],
            ),
            linear_spans: [ComputeLinearCbufSpan::EMPTY; COMPUTE_CBUF_LINEAR_SPAN_WAYS],
            arena_mru: ComputeArenaMru::EMPTY,
            direct_arenas: [[ComputeDirectCbufArena::EMPTY; COMPUTE_DIRECT_ARENA_WAYS];
                TOTAL_CP_UNIFORM_BUFFERS],
            slot_va_sizes: [(0, 0); TOTAL_CP_UNIFORM_BUFFERS],
            slot_va_sizes_valid: false,
            next_evict: 0,
        }
    }

    #[inline]
    fn set_slot_va_sizes_qmd_v3(&mut self, va: &[u64; 8], sz: &[u64; 8]) {
        self.slot_va_sizes = [(0, 0); TOTAL_CP_UNIFORM_BUFFERS];
        for i in 0..8.min(TOTAL_CP_UNIFORM_BUFFERS) {
            self.slot_va_sizes[i] = (va[i], sz[i]);
        }
        self.slot_va_sizes_valid = true;
    }

    #[inline]
    fn set_slot_va_sizes(&mut self, va_sizes: &[(u64, u64); TOTAL_CP_UNIFORM_BUFFERS]) {
        self.slot_va_sizes = *va_sizes;
        self.slot_va_sizes_valid = true;
    }

    /// Synchronizes this persistent cache against the current channel, buffer
    /// manager, backing view, and pre-fetched `cpu_remap_gen`.
    ///
    /// Backends returning `cur_cpu_remap_gen == 0` clear the cache at the start
    /// of each dispatch (allowing intra-dispatch reuse without stale
    /// cross-dispatch pointers).
    #[inline]
    fn prepare_with_remap_gen(
        &mut self,
        buffer_manager: &crate::memory::BufferManager,
        mm_id: u64,
        cur_cpu_remap_gen: u64,
        backing_host: Option<(usize, usize)>,
    ) {
        let bm_ptr = std::ptr::from_ref(buffer_manager) as usize;
        let (backing_base, backing_size) = backing_host.unwrap_or((0, 0));
        if cur_cpu_remap_gen == 0
            || self.cpu_remap_gen != cur_cpu_remap_gen
            || self.mm_id != mm_id
            || self.bm_ptr != bm_ptr
            || self.backing_base != backing_base
            || self.backing_size != backing_size
        {
            self.entries = [PersistentComputeCbufPage::EMPTY; COMPUTE_CBUF_PERSISTENT_SLOTS];
            self.tlb
                .fill([ComputeCbufBackingTlbEntry::EMPTY; COMPUTE_CBUF_BACKING_TLB_WAYS]);
            self.multi_page_spans.fill(ComputeMultiPageSpanEntry::EMPTY);
            self.linear_spans.fill(ComputeLinearCbufSpan::EMPTY);
            self.arena_mru = ComputeArenaMru::EMPTY;
            self.direct_arenas
                .fill([ComputeDirectCbufArena::EMPTY; COMPUTE_DIRECT_ARENA_WAYS]);
            self.slot_va_sizes = [(0, 0); TOTAL_CP_UNIFORM_BUFFERS];
            self.slot_va_sizes_valid = false;
            self.next_evict = 0;
            self.mm_id = mm_id;
            self.bm_ptr = bm_ptr;
            self.backing_base = backing_base;
            self.backing_size = backing_size;
            self.cpu_remap_gen = cur_cpu_remap_gen;
        }
    }

    /// Looks up or translates a 4 KiB CPU-VA page into a linear DRAM backing
    /// host base pointer, caching the mapping in `self.tlb` and coalescing into
    /// `self.linear_spans` for the current `(mm_id, cpu_remap_gen, backing_host)`.
    #[inline]
    fn resolve_page_host_addr(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        cpu_va_page: u64,
        backing_base: usize,
        backing_size: usize,
    ) -> Option<usize> {
        let set = compute_cbuf_backing_tlb_set(cpu_va_page);
        let ways = &mut self.tlb[set];
        if ways[0].cpu_va_page == cpu_va_page && ways[0].page_host_addr != 0 {
            return Some(ways[0].page_host_addr);
        }
        if ways[1].cpu_va_page == cpu_va_page && ways[1].page_host_addr != 0 {
            let hit = ways[1];
            ways.swap(1, 0);
            return Some(hit.page_host_addr);
        }
        let page_pa = memory_manager
            .physical()
            .translate_to_backing_pa(cpu_va_page)
            .filter(|&pa| {
                (pa & (COMPUTE_CBUF_PAGE_SIZE - 1)) == 0
                    && usize::try_from(pa)
                        .ok()
                        .and_then(|p| p.checked_add(COMPUTE_CBUF_PAGE_SIZE as usize))
                        .is_some_and(|end| end <= backing_size)
            })?;
        let page_host_addr = backing_base.wrapping_add(page_pa as usize);
        let ways = &mut self.tlb[set];
        ways[1] = ways[0];
        ways[0] = ComputeCbufBackingTlbEntry {
            cpu_va_page,
            page_host_addr,
        };
        if self.cpu_remap_gen != 0 {
            let spans =
                std::cell::Cell::from_mut(self.linear_spans.as_mut_slice()).as_slice_of_cells();
            record_compute_linear_span_cells(
                spans,
                cpu_va_page,
                COMPUTE_CBUF_PAGE_SIZE,
                page_host_addr,
            );
            let s0 = self.linear_spans[0];
            if s0.host_base != 0 {
                self.arena_mru = ComputeArenaMru {
                    va_base: s0.va_start,
                    va_end: s0.va_end,
                    host_base: s0.host_base,
                    remap_gen: self.cpu_remap_gen,
                };
            }
        }
        Some(page_host_addr)
    }

    /// Resolves `[cpu_va, cpu_va + len)` to a direct contiguous host address
    /// inside `backing_host` using `linear_spans`, `multi_page_spans`, and
    /// `self.tlb`, returning `Some(host_addr)` when all covered 4 KiB pages are
    /// contiguous in linear DRAM (or `None` if `backing_host` is unavailable or
    /// multi-page non-contiguous).
    #[inline]
    fn resolve_contiguous_span(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        backing_host: Option<(usize, usize)>,
        cpu_va: u64,
        len: usize,
    ) -> Option<usize> {
        let (backing_base, backing_size) = backing_host?;
        if len == 0 {
            return None;
        }
        let end_va = cpu_va.checked_add(len as u64)?;
        if self.cpu_remap_gen != 0 {
            let spans =
                std::cell::Cell::from_mut(self.linear_spans.as_mut_slice()).as_slice_of_cells();
            let hit = lookup_compute_linear_span_cells(spans, cpu_va, end_va);
            if hit != 0 {
                return Some(hit);
            }
        }
        let first_va_page = cpu_va & !(COMPUTE_CBUF_PAGE_SIZE - 1);
        let last_va_page = (end_va - 1) & !(COMPUTE_CBUF_PAGE_SIZE - 1);
        let start_page_off = (cpu_va & (COMPUTE_CBUF_PAGE_SIZE - 1)) as usize;
        if first_va_page == last_va_page {
            let page_host_addr = self.resolve_page_host_addr(
                memory_manager,
                first_va_page,
                backing_base,
                backing_size,
            )?;
            return Some(page_host_addr.wrapping_add(start_page_off));
        }
        let num_pages = ((last_va_page - first_va_page) >> 12) + 1;
        if num_pages > 16 {
            return None;
        }
        let num_pages_u8 = num_pages as u8;
        let first_page_host_addr = if self.cpu_remap_gen != 0 {
            let slot = compute_cbuf_multi_page_span_slot(first_va_page);
            let entry = self.multi_page_spans[slot];
            if entry.first_va_page == first_va_page
                && entry.remap_gen == self.cpu_remap_gen
                && entry.num_pages >= num_pages_u8
            {
                entry.first_page_host_addr
            } else {
                0
            }
        } else {
            0
        };
        let first_page_host_addr = if first_page_host_addr != 0 {
            first_page_host_addr
        } else {
            let first = self.resolve_page_host_addr(
                memory_manager,
                first_va_page,
                backing_base,
                backing_size,
            )?;
            for p in 1..num_pages {
                let page_host_addr = self.resolve_page_host_addr(
                    memory_manager,
                    first_va_page + p * COMPUTE_CBUF_PAGE_SIZE,
                    backing_base,
                    backing_size,
                )?;
                let expected =
                    first.checked_add((p as usize) * (COMPUTE_CBUF_PAGE_SIZE as usize))?;
                if page_host_addr != expected {
                    return None;
                }
            }
            if self.cpu_remap_gen != 0 {
                let slot = compute_cbuf_multi_page_span_slot(first_va_page);
                let prev = self.multi_page_spans[slot];
                if !(prev.first_va_page == first_va_page
                    && prev.remap_gen == self.cpu_remap_gen
                    && prev.num_pages >= num_pages_u8)
                {
                    self.multi_page_spans[slot] = ComputeMultiPageSpanEntry {
                        first_va_page,
                        remap_gen: self.cpu_remap_gen,
                        first_page_host_addr: first,
                        num_pages: num_pages_u8,
                    };
                }
                let spans =
                    std::cell::Cell::from_mut(self.linear_spans.as_mut_slice()).as_slice_of_cells();
                record_compute_linear_span_cells(
                    spans,
                    first_va_page,
                    num_pages * COMPUTE_CBUF_PAGE_SIZE,
                    first,
                );
                let s0 = self.linear_spans[0];
                if s0.host_base != 0 {
                    self.arena_mru = ComputeArenaMru {
                        va_base: s0.va_start,
                        va_end: s0.va_end,
                        host_base: s0.host_base,
                        remap_gen: self.cpu_remap_gen,
                    };
                }
            }
            first
        };
        let host_addr = first_page_host_addr.checked_add(start_page_off)?;
        let rel = host_addr.checked_sub(backing_base)?;
        if rel.checked_add(len).is_none_or(|e| e > backing_size) {
            return None;
        }
        Some(host_addr)
    }

    #[cfg(test)]
    #[inline]
    fn prepare(
        &mut self,
        buffer_manager: &crate::memory::BufferManager,
        memory_manager: &crate::memory::MemoryManager,
        backing_host: Option<(usize, usize)>,
    ) {
        self.prepare_with_remap_gen(
            buffer_manager,
            memory_manager.id(),
            memory_manager.physical().cpu_remap_generation(),
            backing_host,
        );
    }
}

/// Reads a little-endian `i32` from a validated pointer into live guest DRAM.
///
/// # Safety
///
/// `ptr..ptr.add(4)` must lie inside a committed, unprotected linear DRAM
/// backing page valid for the duration of the call.
#[inline]
unsafe fn read_le_i32_from_compute_host_ptr(ptr: *const u8) -> i32 {
    if (ptr as usize) & 3 == 0 {
        // SAFETY: `ptr` is 4-byte aligned and valid for a 4-byte read. A
        // relaxed atomic load compiles to a single 1-cycle load instruction
        // while staying data-race-free against concurrent guest CPU writes.
        #[allow(clippy::cast_ptr_alignment)]
        let atom = unsafe { &*ptr.cast::<std::sync::atomic::AtomicU32>() };
        u32::from_le(atom.load(std::sync::atomic::Ordering::Relaxed)) as i32
    } else {
        let mut bytes = [0u8; 4];
        for (i, dst) in bytes.iter_mut().enumerate() {
            // SAFETY: `ptr.add(i)` is within the validated 4-byte span.
            let atom = unsafe { &*ptr.add(i).cast::<std::sync::atomic::AtomicU8>() };
            *dst = atom.load(std::sync::atomic::Ordering::Relaxed);
        }
        i32::from_le_bytes(bytes)
    }
}

/// Bulk constant-buffer reader for compute texture/image binding commits,
/// borrowing an 8-slot persistent host-mapped 4 KiB DRAM page cache across
/// dispatches so repeated word reads become 1-cycle L1 loads with zero
/// `translate_to_backing_pa` calls.
struct ComputeCbufReader<'a> {
    buffer_manager: &'a crate::memory::BufferManager,
    memory_manager: &'a crate::memory::MemoryManager,
    /// The only stage of the program, for handles that it computes.
    shaders: &'a [Option<CachedShaderStage>],
    /// Bitmask of compute CB slots read by this program's texture/sampler handles
    /// (`u32::MAX` falls back to the global compute uniform buffer generation).
    tex_cb_slot_mask: u32,
    /// Bitmask of compute CB slots read by this program's storage-image handles
    /// (`u32::MAX` falls back to the global compute uniform buffer generation).
    img_cb_slot_mask: u32,
    /// 8-slot host-page cache borrowed from `ComputeClass::cp_cbuf_page_cache`.
    cached_pages: &'a [std::cell::Cell<PersistentComputeCbufPage>],
    /// 128-entry 2-way page-keyed `(cpu_va_page -> page_host_addr)` TLB borrowed
    /// from `ComputeClass::cp_cbuf_page_cache`.
    backing_tlb:
        &'a [std::cell::Cell<[ComputeCbufBackingTlbEntry; COMPUTE_CBUF_BACKING_TLB_WAYS]>],
    /// 256-entry verified multi-page contiguous VA span cache borrowed from
    /// `ComputeClass::cp_cbuf_page_cache`.
    multi_page_spans: &'a [std::cell::Cell<ComputeMultiPageSpanEntry>],
    /// 32-entry `slot_gen`-independent contiguous linear-DRAM span cache borrowed
    /// from `ComputeClass::cp_cbuf_page_cache` for dynamic ring-buffer compute CBs.
    linear_spans: &'a [std::cell::Cell<ComputeLinearCbufSpan>],
    /// 1-entry direct arena MRU `(va_base, va_end, host_base, remap_gen)` checked
    /// before `cached_pages` and `linear_spans` in `single_cb_host_window`.
    arena_mru: &'a std::cell::Cell<ComputeArenaMru>,
    /// Per-slot 2-way GPU-VA -> linear host DRAM direct arena cache checked
    /// ahead of `single_range_slot_bounds` and `arena_mru` in `single_cb_host_window`.
    direct_arenas: &'a [std::cell::Cell<[ComputeDirectCbufArena; COMPUTE_DIRECT_ARENA_WAYS]>],
    /// Live `(gpu_va, size)` per compute CB slot for this dispatch when populated
    /// by `dispatch_qmd_v3` / `dispatch_single_qmd`.
    slot_va_sizes: Option<&'a [(u64, u64); TOTAL_CP_UNIFORM_BUFFERS]>,
    /// Hoisted `MemoryManager::remap_generation()` captured once at reader construction
    /// so `single_cb_host_window` skips per-slot `Acquire` atomics.
    gpu_remap_gen: u64,
    /// Validated `cpu_remap_gen` from `PersistentComputeCbufPageCache` (`0` when unavailable).
    cached_remap_gen: u64,
    /// Round-robin eviction cursor (`0..8`).
    next_evict: &'a std::cell::Cell<u8>,
    /// Lazy query state for `memory_manager.physical().backing_host_info()`.
    backing_state: std::cell::Cell<u8>,
    /// Cached linear DRAM backing `(base_ptr, size)` when `backing_state == AVAILABLE`.
    backing_base: std::cell::Cell<usize>,
    backing_size: std::cell::Cell<usize>,
    /// 1-entry cached `(cbuf_slot, sub_addr, sub_size)` for single-range dynamic-CB
    /// reads within this dispatch (`cbuf_slot == u16::MAX` when empty).
    last_slot_bounds: std::cell::Cell<(u16, u64, u64)>,
}

impl<'a> ComputeCbufReader<'a> {
    #[cfg(test)]
    #[inline]
    fn new(
        buffer_manager: &'a crate::memory::BufferManager,
        memory_manager: &'a crate::memory::MemoryManager,
        shaders: &'a [Option<CachedShaderStage>],
        cb_slot_mask: u32,
        page_cache: &'a mut PersistentComputeCbufPageCache,
    ) -> Self {
        let backing_host = memory_manager
            .physical()
            .backing_host_info()
            .filter(|&(base, size)| base != 0 && size >= COMPUTE_CBUF_PAGE_SIZE as usize);
        page_cache.prepare(buffer_manager, memory_manager, backing_host);
        let (state, base, size) = match backing_host {
            Some((base, size)) => (COMPUTE_BACKING_AVAILABLE, base, size),
            None => (COMPUTE_BACKING_UNQUERIED, 0, 0),
        };
        let cached_remap_gen = page_cache.cpu_remap_gen;
        let gpu_remap_gen = memory_manager.remap_generation();
        let slot_va_sizes = page_cache
            .slot_va_sizes_valid
            .then_some(&page_cache.slot_va_sizes);
        Self {
            buffer_manager,
            memory_manager,
            shaders,
            tex_cb_slot_mask: cb_slot_mask,
            img_cb_slot_mask: cb_slot_mask,
            cached_pages: std::cell::Cell::from_mut(page_cache.entries.as_mut_slice())
                .as_slice_of_cells(),
            backing_tlb: std::cell::Cell::from_mut(page_cache.tlb.as_mut_slice())
                .as_slice_of_cells(),
            multi_page_spans: std::cell::Cell::from_mut(&mut page_cache.multi_page_spans[..])
                .as_slice_of_cells(),
            linear_spans: std::cell::Cell::from_mut(page_cache.linear_spans.as_mut_slice())
                .as_slice_of_cells(),
            arena_mru: std::cell::Cell::from_mut(&mut page_cache.arena_mru),
            direct_arenas: std::cell::Cell::from_mut(page_cache.direct_arenas.as_mut_slice())
                .as_slice_of_cells(),
            slot_va_sizes,
            gpu_remap_gen,
            cached_remap_gen,
            next_evict: std::cell::Cell::from_mut(&mut page_cache.next_evict),
            backing_state: std::cell::Cell::new(state),
            backing_base: std::cell::Cell::new(base),
            backing_size: std::cell::Cell::new(size),
            last_slot_bounds: std::cell::Cell::new((u16::MAX, 0, 0)),
        }
    }

    #[inline]
    fn new_with_cache(
        buffer_manager: &'a crate::memory::BufferManager,
        memory_manager: &'a crate::memory::MemoryManager,
        shaders: &'a [Option<CachedShaderStage>],
        tex_cb_slot_mask: u32,
        img_cb_slot_mask: u32,
        backing_host: Option<(usize, usize)>,
        page_cache: &'a mut PersistentComputeCbufPageCache,
    ) -> Self {
        let (state, base, size) = match backing_host {
            Some((base, size)) => (COMPUTE_BACKING_AVAILABLE, base, size),
            None => (COMPUTE_BACKING_UNAVAILABLE, 0, 0),
        };
        let cached_remap_gen = page_cache.cpu_remap_gen;
        let gpu_remap_gen = memory_manager.remap_generation();
        let slot_va_sizes = page_cache
            .slot_va_sizes_valid
            .then_some(&page_cache.slot_va_sizes);
        Self {
            buffer_manager,
            memory_manager,
            shaders,
            tex_cb_slot_mask,
            img_cb_slot_mask,
            cached_pages: std::cell::Cell::from_mut(page_cache.entries.as_mut_slice())
                .as_slice_of_cells(),
            backing_tlb: std::cell::Cell::from_mut(page_cache.tlb.as_mut_slice())
                .as_slice_of_cells(),
            multi_page_spans: std::cell::Cell::from_mut(&mut page_cache.multi_page_spans[..])
                .as_slice_of_cells(),
            linear_spans: std::cell::Cell::from_mut(page_cache.linear_spans.as_mut_slice())
                .as_slice_of_cells(),
            arena_mru: std::cell::Cell::from_mut(&mut page_cache.arena_mru),
            direct_arenas: std::cell::Cell::from_mut(page_cache.direct_arenas.as_mut_slice())
                .as_slice_of_cells(),
            slot_va_sizes,
            gpu_remap_gen,
            cached_remap_gen,
            next_evict: std::cell::Cell::from_mut(&mut page_cache.next_evict),
            backing_state: std::cell::Cell::new(state),
            backing_base: std::cell::Cell::new(base),
            backing_size: std::cell::Cell::new(size),
            last_slot_bounds: std::cell::Cell::new((u16::MAX, 0, 0)),
        }
    }

    #[inline]
    fn seed_direct_arena(&self, slot: usize) {
        const MAX_DIRECT_ARENA_PROBE: u64 = 4 * 1024 * 1024;
        if self.cached_remap_gen == 0 || slot >= TOTAL_CP_UNIFORM_BUFFERS {
            return;
        }
        let Some(slot_vas) = self.slot_va_sizes else {
            return;
        };
        if (self.buffer_manager.get_compute_uniform_buffer_use_mask() & (1u32 << slot)) == 0 {
            return;
        }
        let (gpu_va, cb_size) = slot_vas[slot];
        if gpu_va == 0 || cb_size == 0 {
            return;
        }
        let gpu_page = gpu_va & !(COMPUTE_CBUF_PAGE_SIZE - 1);
        let pa_page = self.memory_manager.translate(gpu_page);
        if pa_page == PTE_UNMAPPED || (pa_page & (COMPUTE_CBUF_PAGE_SIZE - 1)) != 0 {
            return;
        }
        let gpu_contig = self
            .memory_manager
            .get_contiguous_mapped_size(gpu_page, MAX_DIRECT_ARENA_PROBE)
            & !(COMPUTE_CBUF_PAGE_SIZE - 1);
        if gpu_contig < COMPUTE_CBUF_PAGE_SIZE {
            return;
        }
        let Some((backing_base, backing_size)) = self.backing_host() else {
            return;
        };
        let resolved_span = if let Some((dram_pa, dram_contig)) = self
            .memory_manager
            .physical()
            .translate_contiguous_backing_run(pa_page, gpu_contig)
        {
            let dram_contig_aligned = dram_contig & !(COMPUTE_CBUF_PAGE_SIZE - 1);
            usize::try_from(dram_pa).ok().and_then(|dram_off| {
                let len = usize::try_from(dram_contig_aligned).ok()?;
                if dram_contig_aligned >= COMPUTE_CBUF_PAGE_SIZE
                    && (dram_off & 3) == 0
                    && dram_off.checked_add(len).is_some_and(|e| e <= backing_size)
                {
                    Some((
                        gpu_page,
                        gpu_page.checked_add(dram_contig_aligned)?,
                        backing_base.wrapping_add(dram_off),
                    ))
                } else {
                    None
                }
            })
        } else {
            let span = self.linear_spans[0].get();
            if span.host_base != 0
                && pa_page >= span.va_start
                && pa_page < span.va_end
                && (span.host_base & 3) == 0
            {
                let ov_end = pa_page.saturating_add(gpu_contig).min(span.va_end);
                let ov_len = ov_end.saturating_sub(pa_page);
                if ov_len >= COMPUTE_CBUF_PAGE_SIZE {
                    let host_base = span
                        .host_base
                        .wrapping_add((pa_page - span.va_start) as usize);
                    gpu_page
                        .checked_add(ov_len)
                        .map(|va_end| (gpu_page, va_end, host_base))
                } else {
                    None
                }
            } else {
                None
            }
        };
        let Some((va_base, va_end, host_base)) = resolved_span else {
            return;
        };
        if self.memory_manager.remap_generation() != self.gpu_remap_gen
            || self.memory_manager.physical().cpu_remap_generation() != self.cached_remap_gen
        {
            return;
        }
        let new_arena = ComputeDirectCbufArena {
            va_base,
            va_end,
            host_base,
            remap_gen: self.gpu_remap_gen,
        };
        let ways = self.direct_arenas[slot].get();
        if ways[0].host_base != 0
            && ways[0].remap_gen == self.gpu_remap_gen
            && ways[0].va_base <= va_end
            && va_base <= ways[0].va_end
        {
            self.direct_arenas[slot].set([new_arena, ways[1]]);
        } else {
            self.direct_arenas[slot].set([new_arena, ways[0]]);
        }
    }

    #[inline]
    fn lookup_arena_mru(&self, cpu_va_start: u64, cpu_va_end: u64) -> usize {
        let mru = self.arena_mru.get();
        if mru.host_base != 0
            && mru.remap_gen == self.cached_remap_gen
            && cpu_va_start >= mru.va_base
            && cpu_va_end <= mru.va_end
        {
            mru.host_base
                .wrapping_add((cpu_va_start - mru.va_base) as usize)
        } else {
            0
        }
    }

    #[inline]
    fn sync_arena_mru_from_top_span(&self) {
        let s0 = self.linear_spans[0].get();
        if s0.host_base != 0 {
            self.arena_mru.set(ComputeArenaMru {
                va_base: s0.va_start,
                va_end: s0.va_end,
                host_base: s0.host_base,
                remap_gen: self.cached_remap_gen,
            });
        }
    }

    #[inline]
    fn lookup_linear_span(&self, cpu_va_start: u64, cpu_va_end: u64) -> usize {
        if self.cached_remap_gen == 0 {
            return 0;
        }
        let hit = lookup_compute_linear_span_cells(self.linear_spans, cpu_va_start, cpu_va_end);
        if hit != 0 {
            self.sync_arena_mru_from_top_span();
        }
        hit
    }

    #[inline]
    fn record_linear_span(&self, va_start: u64, byte_len: u64, host_base: usize) {
        if self.cached_remap_gen == 0 {
            return;
        }
        record_compute_linear_span_cells(self.linear_spans, va_start, byte_len, host_base);
        self.sync_arena_mru_from_top_span();
    }

    #[inline]
    fn lookup_multi_page_span(&self, first_va_page: u64, num_pages: u8) -> usize {
        let remap_gen = self.cached_remap_gen;
        if remap_gen == 0 {
            return 0;
        }
        let entry = self.multi_page_spans[compute_cbuf_multi_page_span_slot(first_va_page)].get();
        if entry.first_va_page == first_va_page
            && entry.remap_gen == remap_gen
            && entry.num_pages >= num_pages
        {
            entry.first_page_host_addr
        } else {
            0
        }
    }

    #[inline]
    fn insert_multi_page_span(
        &self,
        first_va_page: u64,
        num_pages: u8,
        first_page_host_addr: usize,
    ) {
        let remap_gen = self.cached_remap_gen;
        if remap_gen == 0 {
            return;
        }
        let slot = compute_cbuf_multi_page_span_slot(first_va_page);
        let prev = self.multi_page_spans[slot].get();
        if !(prev.first_va_page == first_va_page
            && prev.remap_gen == remap_gen
            && prev.num_pages >= num_pages)
        {
            self.multi_page_spans[slot].set(ComputeMultiPageSpanEntry {
                first_va_page,
                remap_gen,
                first_page_host_addr,
                num_pages,
            });
        }
        self.record_linear_span(
            first_va_page,
            u64::from(num_pages) * COMPUTE_CBUF_PAGE_SIZE,
            first_page_host_addr,
        );
    }

    #[inline]
    fn single_range_slot_bounds(&self, cbuf_slot: usize, tag: u16) -> (u64, u64) {
        let cached = self.last_slot_bounds.get();
        if cached.0 == tag {
            return (cached.1, cached.2);
        }
        if (self.buffer_manager.get_compute_uniform_buffer_use_mask() & (1u32 << cbuf_slot)) == 0 {
            return (PTE_UNMAPPED, 0);
        }
        let bounds = self
            .buffer_manager
            .get_uniform_buffer_bounds(true, 0, cbuf_slot);
        if bounds.range.count() == 1 {
            let sub = bounds.range.get_sub_range(0);
            let addr = sub.address();
            let sz = sub.size();
            if addr == PTE_UNMAPPED {
                (PTE_UNMAPPED, 0)
            } else {
                self.last_slot_bounds.set((tag, addr, sz));
                (addr, sz)
            }
        } else {
            (PTE_UNMAPPED, 0)
        }
    }

    #[inline]
    fn lookup_page_tlb(&self, cpu_va_page: u64) -> usize {
        let set = compute_cbuf_backing_tlb_set(cpu_va_page);
        let ways = self.backing_tlb[set].get();
        if ways[0].cpu_va_page == cpu_va_page {
            ways[0].page_host_addr
        } else if ways[1].cpu_va_page == cpu_va_page {
            self.backing_tlb[set].set([ways[1], ways[0]]);
            ways[1].page_host_addr
        } else {
            0
        }
    }

    #[inline]
    fn insert_page_tlb(&self, cpu_va_page: u64, page_host_addr: usize) {
        let set = compute_cbuf_backing_tlb_set(cpu_va_page);
        let ways = self.backing_tlb[set].get();
        let entry = ComputeCbufBackingTlbEntry {
            cpu_va_page,
            page_host_addr,
        };
        if ways[0].cpu_va_page == cpu_va_page {
            self.backing_tlb[set].set([entry, ways[1]]);
        } else {
            self.backing_tlb[set].set([entry, ways[0]]);
        }
        self.record_linear_span(cpu_va_page, COMPUTE_CBUF_PAGE_SIZE, page_host_addr);
    }

    #[inline]
    fn backing_host(&self) -> Option<(usize, usize)> {
        match self.backing_state.get() {
            COMPUTE_BACKING_AVAILABLE => Some((self.backing_base.get(), self.backing_size.get())),
            COMPUTE_BACKING_UNAVAILABLE => None,
            _ => self.init_backing_host(),
        }
    }

    #[cold]
    #[inline(never)]
    fn init_backing_host(&self) -> Option<(usize, usize)> {
        if let Some((base, size)) = self
            .memory_manager
            .physical()
            .backing_host_info()
            .filter(|&(base, size)| base != 0 && size >= COMPUTE_CBUF_PAGE_SIZE as usize)
        {
            self.backing_base.set(base);
            self.backing_size.set(size);
            self.backing_state.set(COMPUTE_BACKING_AVAILABLE);
            Some((base, size))
        } else {
            self.backing_state.set(COMPUTE_BACKING_UNAVAILABLE);
            None
        }
    }

    #[inline]
    fn lookup_cached_page(
        &self,
        tag: u16,
        slot_gen: u64,
        byte_off: u64,
    ) -> Option<PersistentComputeCbufPage> {
        for slot in self.cached_pages {
            let page = slot.get();
            if page.tag == tag
                && page.slot_gen == slot_gen
                && byte_off >= page.cbuf_min_off
                && (byte_off - page.cbuf_min_off) <= u64::from(page.max_delta)
            {
                return Some(page);
            }
        }
        None
    }

    fn resolve_and_cache_page(
        &self,
        tag: u16,
        slot_gen: u64,
        bounds: &crate::memory::BufferBounds,
        byte_off: u64,
        backing_base: usize,
        backing_size: usize,
    ) -> Option<PersistentComputeCbufPage> {
        let mut rem = byte_off;
        for i in 0..bounds.range.count() {
            let sub = bounds.range.get_sub_range(i);
            if rem < sub.size() {
                let sub_addr = sub.address();
                if sub_addr == PTE_UNMAPPED {
                    return None;
                }
                let cpu_va = sub_addr.wrapping_add(rem);
                let page_off = cpu_va & (COMPUTE_CBUF_PAGE_SIZE - 1);
                let sub_cbuf_start = byte_off - rem;
                let sub_cbuf_end = sub_cbuf_start.saturating_add(sub.size());

                // Intersect the single 4 KiB CPU-VA page containing `cpu_va`
                // with `[sub_cbuf_start, sub_cbuf_end)` so every byte in the
                // cached window is guaranteed contiguous in the backing view.
                let back = rem.min(page_off);
                let cbuf_min_off = byte_off - back;
                let cpu_va_at_min = cpu_va.wrapping_sub(back);
                let start_page_off = cpu_va_at_min & (COMPUTE_CBUF_PAGE_SIZE - 1);
                let page_rem = COMPUTE_CBUF_PAGE_SIZE - start_page_off;
                let cbuf_max_off = cbuf_min_off.saturating_add(page_rem).min(sub_cbuf_end);

                let slice_len = cbuf_max_off - cbuf_min_off;
                if !(4..=COMPUTE_CBUF_PAGE_SIZE).contains(&slice_len)
                    || (byte_off - cbuf_min_off) > slice_len - 4
                {
                    return None;
                }

                let va_page = cpu_va_at_min & !(COMPUTE_CBUF_PAGE_SIZE - 1);
                let host_addr = {
                    let tlb_addr = self.lookup_page_tlb(va_page);
                    if tlb_addr != 0 {
                        tlb_addr.wrapping_add(start_page_off as usize)
                    } else if let Some(page_pa) = self
                        .memory_manager
                        .physical()
                        .translate_to_backing_pa(va_page)
                        .filter(|&pa| {
                            (pa & (COMPUTE_CBUF_PAGE_SIZE - 1)) == 0
                                && usize::try_from(pa)
                                    .ok()
                                    .and_then(|p| p.checked_add(COMPUTE_CBUF_PAGE_SIZE as usize))
                                    .is_some_and(|end| end <= backing_size)
                        })
                    {
                        let page_host_addr = backing_base.wrapping_add(page_pa as usize);
                        self.insert_page_tlb(va_page, page_host_addr);
                        page_host_addr.wrapping_add(start_page_off as usize)
                    } else {
                        let backing_pa = self
                            .memory_manager
                            .physical()
                            .translate_to_backing_pa(cpu_va_at_min)?;
                        let backing_page_off = backing_pa & (COMPUTE_CBUF_PAGE_SIZE - 1);
                        if backing_page_off + slice_len > COMPUTE_CBUF_PAGE_SIZE {
                            return None;
                        }
                        let backing_pa_usize = usize::try_from(backing_pa).ok()?;
                        let slice_len_usize = slice_len as usize;
                        let backing_end = backing_pa_usize.checked_add(slice_len_usize)?;
                        if backing_end > backing_size {
                            return None;
                        }
                        backing_base.wrapping_add(backing_pa_usize)
                    }
                };
                let entry = PersistentComputeCbufPage {
                    tag,
                    max_delta: (slice_len - 4) as u32,
                    slot_gen,
                    cbuf_min_off,
                    host_addr,
                };
                // Prefer overwriting an empty slot or a stale entry from the
                // same CB slot before advancing round-robin eviction.
                let mut evict =
                    (self.next_evict.get() as usize) & (COMPUTE_CBUF_PERSISTENT_SLOTS - 1);
                let mut reused_slot = false;
                for (slot_idx, cell) in self.cached_pages.iter().enumerate() {
                    let prev = cell.get();
                    if prev.tag == EMPTY_COMPUTE_CBUF_TAG
                        || (prev.tag == tag && prev.slot_gen != slot_gen)
                    {
                        evict = slot_idx;
                        reused_slot = true;
                        break;
                    }
                }
                self.cached_pages[evict].set(entry);
                if !reused_slot {
                    self.next_evict
                        .set(((evict + 1) & (COMPUTE_CBUF_PERSISTENT_SLOTS - 1)) as u8);
                }
                return Some(entry);
            }
            rem -= sub.size();
        }
        None
    }

    #[inline(never)]
    fn read_word_slow(&self, cbuf_slot: usize, tag: u16, slot_gen: u64, byte_off: u64) -> i32 {
        let bounds = self
            .buffer_manager
            .get_uniform_buffer_bounds(true, 0, cbuf_slot);
        if let Some((backing_base, backing_size)) = self.backing_host() {
            if let Some(entry) = self.resolve_and_cache_page(
                tag,
                slot_gen,
                bounds,
                byte_off,
                backing_base,
                backing_size,
            ) {
                let delta = (byte_off - entry.cbuf_min_off) as usize;
                // SAFETY: `resolve_and_cache_page` validated `delta <= max_delta`
                // within the committed 4 KiB DRAM backing page.
                return unsafe {
                    read_le_i32_from_compute_host_ptr((entry.host_addr as *const u8).add(delta))
                };
            }
        }
        let mut bytes = [0u8; 4];
        if read_bounds_bytes(self.memory_manager, bounds, byte_off, &mut bytes) {
            i32::from_le_bytes(bytes)
        } else {
            0
        }
    }
    /// Resolves a multi-page contiguous linear-DRAM [`CbufHostWindow`] covering
    /// `[min_word, max_word]` of compute constant-buffer `cbuf_slot`.
    fn single_cb_multi_page_host_window(
        &self,
        cbuf_slot: usize,
        min_word: i32,
        max_word: i32,
        min_off: u64,
        max_off: u64,
    ) -> Option<CbufHostWindow<'_>> {
        const MAX_MULTI_PAGE_WINDOW_PAGES: u64 = 16;

        let max_end = max_off.checked_add(4)?;
        let span_bytes = max_end.checked_sub(min_off)?;
        if span_bytes == 0 || span_bytes > MAX_MULTI_PAGE_WINDOW_PAGES * COMPUTE_CBUF_PAGE_SIZE {
            return None;
        }
        let (backing_base, backing_size) = self.backing_host()?;
        let bounds = self
            .buffer_manager
            .get_uniform_buffer_bounds(true, 0, cbuf_slot);

        let mut sub_cbuf_start = 0u64;
        let mut cpu_va_start = None;
        for i in 0..bounds.range.count() {
            let sub = bounds.range.get_sub_range(i);
            let sub_cbuf_end = sub_cbuf_start.saturating_add(sub.size());
            if min_off >= sub_cbuf_start && max_end <= sub_cbuf_end {
                let sub_addr = sub.address();
                if sub_addr == PTE_UNMAPPED {
                    return None;
                }
                cpu_va_start = sub_addr.checked_add(min_off - sub_cbuf_start);
                break;
            }
            sub_cbuf_start = sub_cbuf_end;
        }
        let cpu_va_start = cpu_va_start?;
        let cpu_va_end = cpu_va_start.checked_add(span_bytes)?;
        let first_va_page = cpu_va_start & !(COMPUTE_CBUF_PAGE_SIZE - 1);
        let last_va_page = (cpu_va_end - 1) & !(COMPUTE_CBUF_PAGE_SIZE - 1);
        let num_pages = ((last_va_page - first_va_page) >> 12) + 1;
        if !(2..=MAX_MULTI_PAGE_WINDOW_PAGES).contains(&num_pages) {
            return None;
        }

        let num_pages_u8 = num_pages as u8;
        let cached_first_host = self.lookup_multi_page_span(first_va_page, num_pages_u8);
        let first_page_host_addr = if cached_first_host != 0 {
            cached_first_host
        } else {
            let mut first_host = 0usize;
            for p in 0..num_pages {
                let va_page = first_va_page + p * COMPUTE_CBUF_PAGE_SIZE;
                let page_host_addr = {
                    let tlb_addr = self.lookup_page_tlb(va_page);
                    if tlb_addr == 0 {
                        let page_pa = self
                            .memory_manager
                            .physical()
                            .translate_to_backing_pa(va_page)
                            .filter(|&pa| {
                                (pa & (COMPUTE_CBUF_PAGE_SIZE - 1)) == 0
                                    && usize::try_from(pa)
                                        .ok()
                                        .and_then(|off| {
                                            off.checked_add(COMPUTE_CBUF_PAGE_SIZE as usize)
                                        })
                                        .is_some_and(|end| end <= backing_size)
                            })?;
                        let addr = backing_base.wrapping_add(page_pa as usize);
                        self.insert_page_tlb(va_page, addr);
                        addr
                    } else {
                        tlb_addr
                    }
                };
                if p == 0 {
                    first_host = page_host_addr;
                } else {
                    let expected =
                        first_host.checked_add((p as usize) * (COMPUTE_CBUF_PAGE_SIZE as usize))?;
                    if page_host_addr != expected {
                        return None;
                    }
                }
            }
            self.insert_multi_page_span(first_va_page, num_pages_u8, first_host);
            first_host
        };

        let start_page_off = (cpu_va_start & (COMPUTE_CBUF_PAGE_SIZE - 1)) as usize;
        let host_addr = first_page_host_addr.checked_add(start_page_off)?;
        if (host_addr & 3) != 0 || (min_off & 3) != 0 {
            return None;
        }
        let span_usize = usize::try_from(span_bytes).ok()?;
        let rel_backing = host_addr.checked_sub(backing_base)?;
        if rel_backing
            .checked_add(span_usize)
            .is_none_or(|e| e > backing_size)
        {
            return None;
        }
        let word_count = span_usize >> 2;
        if max_word.wrapping_sub(min_word) as usize >= word_count {
            return None;
        }
        // SAFETY: `host_addr` is 4-byte aligned and `[host_addr, host_addr + word_count * 4)`
        // spans `num_pages` verified consecutive committed 4 KiB pages of the
        // unprotected linear DRAM backing view outliving `&self`.
        #[allow(clippy::cast_ptr_alignment)]
        let slice = unsafe {
            std::slice::from_raw_parts(
                (host_addr as *const u8).cast::<std::sync::atomic::AtomicU32>(),
                word_count,
            )
        };
        Some(CbufHostWindow::Dram(slice, min_word))
    }

    #[inline]
    fn stamp_for_mask(&self, mask: u32) -> (u64, u64) {
        let ubo_stamp = if mask == u32::MAX {
            self.buffer_manager.compute_uniform_buffer_generation()
        } else {
            self.buffer_manager.compute_ubo_slots_signature(mask)
        };
        // There is no root table for compute.
        (ubo_stamp, 0)
    }

    fn collect_handle_ubos_for_mask(
        &self,
        mut mask: u32,
        buffer_cache: &crate::memory::BufferCache,
        out_bufs: &mut Vec<(std::sync::Weak<crate::memory::buffer::Buffer>, u64)>,
    ) -> Option<u64> {
        use ryujinx_memory::range::AddressRange as _;

        out_bufs.clear();
        if mask == u32::MAX {
            return None;
        }
        if mask == 0 {
            return Some(0);
        }
        let use_mask = self.buffer_manager.get_compute_uniform_buffer_use_mask();
        let mut bloom = 0u64;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if slot >= TOTAL_CP_UNIFORM_BUFFERS {
                return None;
            }
            if (use_mask & (1u32 << slot)) == 0 {
                continue;
            }
            let bounds = self.buffer_manager.get_uniform_buffer_bounds(true, 0, slot);
            for i in 0..bounds.range.count() {
                let sub = bounds.range.get_sub_range(i);
                let sub_addr = sub.address();
                if sub_addr == PTE_UNMAPPED || sub.size() == 0 {
                    continue;
                }
                let buf = buffer_cache.find_buffer_arc(sub_addr, sub.size())?;
                if buf.address() > sub_addr || buf.end_address() < sub.end_address() {
                    return None;
                }
                buf.mark_bound_kind(crate::memory::buffer::BOUND_KIND_UBO);
                let uid = buf.uid();
                bloom |= 1u64 << (uid & 63);
                let ptr = std::sync::Arc::as_ptr(&buf);
                if !out_bufs.iter().any(|(w, _)| std::ptr::eq(w.as_ptr(), ptr)) {
                    out_bufs.push((std::sync::Arc::downgrade(&buf), buf.force_dirty_gen()));
                }
            }
        }
        Some(bloom)
    }
}

impl crate::image::texture_bindings_manager::CbufWordReader for ComputeCbufReader<'_> {
    fn word_address(&self, _stage_index: usize, cbuf_slot: i32, word_offset: i32) -> Option<u64> {
        let slot = usize::try_from(cbuf_slot)
            .ok()
            .filter(|&slot| slot < TOTAL_CP_UNIFORM_BUFFERS)?;
        let bounds = self.buffer_manager.get_uniform_buffer_bounds(true, 0, slot);
        let mut offset = u64::from(word_offset as u32) * 4;
        for i in 0..bounds.range.count() {
            let sub = bounds.range.get_sub_range(i);
            if offset < sub.size() {
                return (sub.address() != PTE_UNMAPPED).then(|| sub.address() + offset);
            }
            offset -= sub.size();
        }
        None
    }

    fn handle_expr(&self, stage_index: usize, index: i32) -> Option<&HandleExpr> {
        let stage = self.shaders.get(stage_index)?.as_ref()?;
        stage.info.as_ref()?.handle_expr(index)
    }

    fn bindings_stamp(&self) -> Option<(u64, u64)> {
        Some(self.stamp_for_mask(union_cb_slot_mask(
            self.tex_cb_slot_mask,
            self.img_cb_slot_mask,
        )))
    }

    fn bindings_stamp_for_stage(&self, _stage_index: usize) -> Option<(u64, u64)> {
        Some(self.stamp_for_mask(self.tex_cb_slot_mask))
    }

    fn bindings_stamp_for_image_stage(&self, _stage_index: usize) -> Option<(u64, u64)> {
        Some(self.stamp_for_mask(self.img_cb_slot_mask))
    }

    fn collect_handle_ubos(
        &self,
        _stage_index: usize,
        buffer_cache: &crate::memory::BufferCache,
        out_bufs: &mut Vec<(std::sync::Weak<crate::memory::buffer::Buffer>, u64)>,
    ) -> Option<u64> {
        self.collect_handle_ubos_for_mask(self.tex_cb_slot_mask, buffer_cache, out_bufs)
    }

    fn collect_image_handle_ubos(
        &self,
        _stage_index: usize,
        buffer_cache: &crate::memory::BufferCache,
        out_bufs: &mut Vec<(std::sync::Weak<crate::memory::buffer::Buffer>, u64)>,
    ) -> Option<u64> {
        self.collect_handle_ubos_for_mask(self.img_cb_slot_mask, buffer_cache, out_bufs)
    }

    #[inline]
    fn cb_slot_generation(&self, _stage_index: usize, cbuf_slot: i32) -> Option<u64> {
        if cbuf_slot < 0 || (cbuf_slot as usize) >= TOTAL_CP_UNIFORM_BUFFERS {
            return None;
        }
        Some(
            self.buffer_manager
                .compute_uniform_slot_generation(cbuf_slot as usize),
        )
    }

    #[inline]
    fn single_cb_host_window(
        &self,
        _stage_index: usize,
        cbuf_slot: i32,
        min_word: i32,
        max_word: i32,
    ) -> Option<CbufHostWindow<'_>> {
        if min_word < 0
            || max_word < min_word
            || cbuf_slot < 0
            || (cbuf_slot as usize) >= TOTAL_CP_UNIFORM_BUFFERS
        {
            return None;
        }
        let slot = cbuf_slot as usize;
        let tag = cbuf_slot as u16;
        let min_off = u64::from(min_word as u32) * 4;
        let max_off = u64::from(max_word as u32) * 4;
        if self.cached_remap_gen != 0 {
            // Step 0: O(1) per-slot 2-way GPU-VA direct arena MRU with hoisted
            // `gpu_remap_gen` (0 `remap_generation()` atomics, 0 `MultiRange`
            // bounds lookups, 0 `linear_spans` scans).
            if let Some(slot_vas) = self.slot_va_sizes {
                let (gpu_va, cb_size) = slot_vas[slot];
                if gpu_va != 0 && cb_size != 0 {
                    if let Some(max_end) = max_off.checked_add(4) {
                        if max_end <= cb_size {
                            if let (Some(va_start), Some(va_end)) =
                                (gpu_va.checked_add(min_off), gpu_va.checked_add(max_end))
                            {
                                let ways = self.direct_arenas[slot].get();
                                let hit_host = if ways[0].host_base != 0
                                    && ways[0].remap_gen == self.gpu_remap_gen
                                    && va_start >= ways[0].va_base
                                    && va_end <= ways[0].va_end
                                {
                                    ways[0]
                                        .host_base
                                        .wrapping_add((va_start - ways[0].va_base) as usize)
                                } else if ways[1].host_base != 0
                                    && ways[1].remap_gen == self.gpu_remap_gen
                                    && va_start >= ways[1].va_base
                                    && va_end <= ways[1].va_end
                                {
                                    self.direct_arenas[slot].set([ways[1], ways[0]]);
                                    ways[1]
                                        .host_base
                                        .wrapping_add((va_start - ways[1].va_base) as usize)
                                } else {
                                    0
                                };
                                if hit_host != 0 && (hit_host & 3) == 0 {
                                    let word_count = ((max_end - min_off) >> 2) as usize;
                                    if (max_word.wrapping_sub(min_word) as usize) < word_count {
                                        // SAFETY: `direct_arenas[slot]` was seeded by intersecting
                                        // a verified contiguous GPU-VA -> PA span at `gpu_remap_gen`
                                        // with a verified linear DRAM backing span at
                                        // `cached_remap_gen`, outliving `&self`.
                                        #[allow(clippy::cast_ptr_alignment)]
                                        let slice = unsafe {
                                            std::slice::from_raw_parts(
                                                (hit_host as *const u8)
                                                    .cast::<std::sync::atomic::AtomicU32>(),
                                                word_count,
                                            )
                                        };
                                        return Some(CbufHostWindow::Dram(slice, min_word));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let (sub_addr, sub_size) = self.single_range_slot_bounds(slot, tag);
            if sub_addr != PTE_UNMAPPED {
                if let Some(max_end) = max_off.checked_add(4) {
                    if max_end <= sub_size {
                        if let (Some(cpu_va_start), Some(cpu_va_end)) =
                            (sub_addr.checked_add(min_off), sub_addr.checked_add(max_end))
                        {
                            let host_addr = self.lookup_arena_mru(cpu_va_start, cpu_va_end);
                            if host_addr != 0 && (host_addr & 3) == 0 {
                                let word_count = ((max_end - min_off) >> 2) as usize;
                                if (max_word.wrapping_sub(min_word) as usize) < word_count {
                                    self.seed_direct_arena(slot);
                                    // SAFETY: `lookup_arena_mru` guarantees
                                    // `[host_addr, host_addr + word_count * 4)` lies inside a
                                    // verified contiguous committed linear DRAM span valid for
                                    // `(mm_id, cpu_remap_gen)` outliving `&self`.
                                    #[allow(clippy::cast_ptr_alignment)]
                                    let slice = unsafe {
                                        std::slice::from_raw_parts(
                                            (host_addr as *const u8)
                                                .cast::<std::sync::atomic::AtomicU32>(),
                                            word_count,
                                        )
                                    };
                                    return Some(CbufHostWindow::Dram(slice, min_word));
                                }
                            }
                        }
                    }
                }
            }
        }
        let slot_gen = self.buffer_manager.compute_uniform_slot_generation(slot);
        let page = if let Some(cached) = self.lookup_cached_page(tag, slot_gen, min_off) {
            cached
        } else {
            if self.cached_remap_gen != 0 {
                let (sub_addr, sub_size) = self.single_range_slot_bounds(slot, tag);
                if sub_addr != PTE_UNMAPPED {
                    if let Some(max_end) = max_off.checked_add(4) {
                        if max_end <= sub_size {
                            if let (Some(cpu_va_start), Some(cpu_va_end)) =
                                (sub_addr.checked_add(min_off), sub_addr.checked_add(max_end))
                            {
                                let host_addr = self.lookup_linear_span(cpu_va_start, cpu_va_end);
                                if host_addr != 0 && (host_addr & 3) == 0 {
                                    let span_bytes = (max_end - min_off) as usize;
                                    let word_count = span_bytes >> 2;
                                    if (max_word.wrapping_sub(min_word) as usize) < word_count {
                                        self.seed_direct_arena(slot);
                                        // SAFETY: `lookup_linear_span` guarantees
                                        // `[host_addr, host_addr + span_bytes)` lies inside
                                        // verified contiguous committed linear DRAM pages
                                        // valid for `(mm_id, cpu_remap_gen)` outliving `&self`.
                                        #[allow(clippy::cast_ptr_alignment)]
                                        let slice = unsafe {
                                            std::slice::from_raw_parts(
                                                (host_addr as *const u8)
                                                    .cast::<std::sync::atomic::AtomicU32>(),
                                                word_count,
                                            )
                                        };
                                        return Some(CbufHostWindow::Dram(slice, min_word));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let (backing_base, backing_size) = self.backing_host()?;
            let bounds = self.buffer_manager.get_uniform_buffer_bounds(true, 0, slot);
            let resolved = self.resolve_and_cache_page(
                tag,
                slot_gen,
                bounds,
                min_off,
                backing_base,
                backing_size,
            )?;
            self.seed_direct_arena(slot);
            resolved
        };
        if min_off < page.cbuf_min_off
            || max_off < page.cbuf_min_off
            || (page.host_addr & 3) != 0
            || (page.cbuf_min_off & 3) != 0
        {
            return None;
        }
        if (max_off - page.cbuf_min_off) > u64::from(page.max_delta) {
            return self
                .single_cb_multi_page_host_window(slot, min_word, max_word, min_off, max_off);
        }
        let base_word = i32::try_from(page.cbuf_min_off >> 2).ok()?;
        let word_count = ((u64::from(page.max_delta) + 4) >> 2) as usize;
        if max_word.wrapping_sub(base_word) as usize >= word_count {
            return None;
        }
        // SAFETY: `page.host_addr` is 4-byte aligned and points to `word_count`
        // consecutive 32-bit words within a single committed 4 KiB page of the
        // unprotected linear DRAM backing view outliving `&self`.
        #[allow(clippy::cast_ptr_alignment)]
        let slice = unsafe {
            std::slice::from_raw_parts(
                (page.host_addr as *const u8).cast::<std::sync::atomic::AtomicU32>(),
                word_count,
            )
        };
        Some(CbufHostWindow::Dram(slice, base_word))
    }

    #[inline]
    fn single_cb_host_window_at(
        &self,
        _stage_index: usize,
        cbuf_slot: i32,
        word_off: usize,
    ) -> Option<CbufHostWindow<'_>> {
        if cbuf_slot < 0 || (cbuf_slot as usize) >= TOTAL_CP_UNIFORM_BUFFERS {
            return None;
        }
        let slot = cbuf_slot as usize;
        let tag = cbuf_slot as u16;
        let byte_off = u64::try_from(word_off).ok()?.checked_mul(4)?;
        if self.cached_remap_gen != 0 {
            let (sub_addr, sub_size) = self.single_range_slot_bounds(slot, tag);
            if sub_addr != PTE_UNMAPPED {
                if let Some(byte_end) = byte_off.checked_add(4) {
                    if byte_end <= sub_size {
                        if let (Some(cpu_va), Some(cpu_va_end)) = (
                            sub_addr.checked_add(byte_off),
                            sub_addr.checked_add(byte_end),
                        ) {
                            let host_addr = self.lookup_arena_mru(cpu_va, cpu_va_end);
                            if host_addr != 0 && (host_addr & 3) == 0 {
                                if let Ok(base_word) = i32::try_from(word_off) {
                                    // SAFETY: `lookup_arena_mru` guarantees
                                    // `[host_addr, host_addr + 4)` lies inside a verified
                                    // committed linear DRAM span outliving `&self`.
                                    #[allow(clippy::cast_ptr_alignment)]
                                    let slice = unsafe {
                                        std::slice::from_raw_parts(
                                            (host_addr as *const u8)
                                                .cast::<std::sync::atomic::AtomicU32>(),
                                            1,
                                        )
                                    };
                                    return Some(CbufHostWindow::Dram(slice, base_word));
                                }
                            }
                        }
                    }
                }
            }
        }
        let slot_gen = self.buffer_manager.compute_uniform_slot_generation(slot);
        let page = if let Some(cached) = self.lookup_cached_page(tag, slot_gen, byte_off) {
            cached
        } else {
            if self.cached_remap_gen != 0 {
                let (sub_addr, sub_size) = self.single_range_slot_bounds(slot, tag);
                if sub_addr != PTE_UNMAPPED {
                    if let Some(byte_end) = byte_off.checked_add(4) {
                        if byte_end <= sub_size {
                            if let (Some(cpu_va), Some(cpu_va_end)) = (
                                sub_addr.checked_add(byte_off),
                                sub_addr.checked_add(byte_end),
                            ) {
                                let host_addr = self.lookup_linear_span(cpu_va, cpu_va_end);
                                if host_addr != 0 && (host_addr & 3) == 0 {
                                    if let Ok(base_word) = i32::try_from(word_off) {
                                        // SAFETY: `lookup_linear_span` guarantees
                                        // `[host_addr, host_addr + 4)` lies inside a verified
                                        // committed linear DRAM page outliving `&self`.
                                        #[allow(clippy::cast_ptr_alignment)]
                                        let slice = unsafe {
                                            std::slice::from_raw_parts(
                                                (host_addr as *const u8)
                                                    .cast::<std::sync::atomic::AtomicU32>(),
                                                1,
                                            )
                                        };
                                        return Some(CbufHostWindow::Dram(slice, base_word));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let (backing_base, backing_size) = self.backing_host()?;
            let bounds = self.buffer_manager.get_uniform_buffer_bounds(true, 0, slot);
            self.resolve_and_cache_page(
                tag,
                slot_gen,
                bounds,
                byte_off,
                backing_base,
                backing_size,
            )?
        };
        if byte_off < page.cbuf_min_off || (page.host_addr & 3) != 0 || (page.cbuf_min_off & 3) != 0
        {
            return None;
        }
        let base_word = i32::try_from(page.cbuf_min_off >> 2).ok()?;
        let base_word_usize = usize::try_from(base_word).ok()?;
        let word_count = ((u64::from(page.max_delta) + 4) >> 2) as usize;
        if word_off.checked_sub(base_word_usize)? >= word_count {
            return None;
        }
        // SAFETY: `page.host_addr` is 4-byte aligned and points to `word_count`
        // consecutive 32-bit words within a single committed 4 KiB page of the
        // unprotected linear DRAM backing view outliving `&self`.
        #[allow(clippy::cast_ptr_alignment)]
        let slice = unsafe {
            std::slice::from_raw_parts(
                (page.host_addr as *const u8).cast::<std::sync::atomic::AtomicU32>(),
                word_count,
            )
        };
        Some(CbufHostWindow::Dram(slice, base_word))
    }

    #[inline]
    fn read_word(&self, _stage_index: usize, cbuf_slot: i32, word_offset: i32) -> i32 {
        if cbuf_slot < 0 || (cbuf_slot as usize) >= TOTAL_CP_UNIFORM_BUFFERS {
            return 0;
        }
        let slot = cbuf_slot as usize;
        let tag = cbuf_slot as u16;
        let slot_gen = self.buffer_manager.compute_uniform_slot_generation(slot);
        let byte_off = u64::from(word_offset as u32) * 4;
        if let Some(page) = self.lookup_cached_page(tag, slot_gen, byte_off) {
            let delta = (byte_off - page.cbuf_min_off) as usize;
            // SAFETY: `delta <= max_delta = slice_len - 4`, so `host_addr + delta .. + 4`
            // lies within the validated committed 4 KiB DRAM backing page.
            return unsafe {
                read_le_i32_from_compute_host_ptr((page.host_addr as *const u8).add(delta))
            };
        }
        if self.cached_remap_gen != 0 {
            let (sub_addr, sub_size) = self.single_range_slot_bounds(slot, tag);
            if sub_addr != PTE_UNMAPPED {
                if let Some(byte_end) = byte_off.checked_add(4) {
                    if byte_end <= sub_size {
                        if let (Some(cpu_va), Some(cpu_va_end)) = (
                            sub_addr.checked_add(byte_off),
                            sub_addr.checked_add(byte_end),
                        ) {
                            let host_addr = self.lookup_linear_span(cpu_va, cpu_va_end);
                            if host_addr != 0 {
                                // SAFETY: `lookup_linear_span` validated `[host_addr, +4)`
                                // inside a committed linear DRAM backing page.
                                return unsafe {
                                    read_le_i32_from_compute_host_ptr(host_addr as *const u8)
                                };
                            }
                        }
                    }
                }
            }
        }
        self.read_word_slow(slot, tag, slot_gen, byte_off)
    }

    fn read_words_strided(
        &self,
        stage_index: usize,
        cbuf_slot: i32,
        start_word: i32,
        word_stride: i32,
        out: &mut [i32],
    ) {
        if out.is_empty() {
            return;
        }
        if cbuf_slot < 0 || (cbuf_slot as usize) >= TOTAL_CP_UNIFORM_BUFFERS {
            out.fill(0);
            return;
        }
        if start_word < 0 || word_stride <= 0 {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = self.read_word(
                    stage_index,
                    cbuf_slot,
                    start_word.wrapping_add((i as i32).wrapping_mul(word_stride)),
                );
            }
            return;
        }
        let slot = cbuf_slot as usize;
        let bounds = self.buffer_manager.get_uniform_buffer_bounds(true, 0, slot);
        if let Some((backing_base, backing_size)) = self.backing_host() {
            let tag = cbuf_slot as u16;
            let slot_gen = self.buffer_manager.compute_uniform_slot_generation(slot);
            let total_size = bounds.range.total_size();
            let byte_step = (word_stride as u64) * 4;
            let mut byte_off = (start_word as u64) * 4;
            let len = out.len();
            let mut i = 0usize;
            while i < len {
                if byte_off >= total_size {
                    out[i..].fill(0);
                    break;
                }
                let page = self
                    .lookup_cached_page(tag, slot_gen, byte_off)
                    .or_else(|| {
                        self.resolve_and_cache_page(
                            tag,
                            slot_gen,
                            bounds,
                            byte_off,
                            backing_base,
                            backing_size,
                        )
                    });
                if let Some(page) = page {
                    let mut delta = byte_off - page.cbuf_min_off;
                    let max_delta = u64::from(page.max_delta);
                    while i < len && delta <= max_delta {
                        // SAFETY: `delta <= max_delta = slice_len - 4`, so
                        // `host_addr + delta .. + 4` lies within the validated
                        // committed 4 KiB DRAM backing page.
                        out[i] = unsafe {
                            read_le_i32_from_compute_host_ptr(
                                (page.host_addr as *const u8).add(delta as usize),
                            )
                        };
                        i += 1;
                        delta += byte_step;
                        let Some(next) = byte_off.checked_add(byte_step) else {
                            out[i..].fill(0);
                            return;
                        };
                        byte_off = next;
                    }
                } else {
                    let mut bytes = [0u8; 4];
                    out[i] = if read_bounds_bytes(self.memory_manager, bounds, byte_off, &mut bytes)
                    {
                        i32::from_le_bytes(bytes)
                    } else {
                        0
                    };
                    i += 1;
                    let Some(next) = byte_off.checked_add(byte_step) else {
                        out[i..].fill(0);
                        break;
                    };
                    byte_off = next;
                }
            }
            return;
        }
        let stride_u = word_stride as usize;
        let span_words = (out.len() - 1).saturating_mul(stride_u).saturating_add(1);
        let span_bytes = span_words.saturating_mul(4);
        if span_bytes > 262_144 {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = self.read_word(
                    stage_index,
                    cbuf_slot,
                    start_word.wrapping_add((i as i32).wrapping_mul(word_stride)),
                );
            }
            return;
        }
        let byte_off = (start_word as u64) * 4;
        thread_local! {
            static CP_CBUF_BULK_SCRATCH: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        CP_CBUF_BULK_SCRATCH.with(|cell| {
            let mut raw = cell.borrow_mut();
            if raw.len() < span_bytes {
                raw.resize(span_bytes, 0);
            }
            let buf = &mut raw[..span_bytes];
            buf.fill(0);
            let _ = read_bounds_bytes(self.memory_manager, bounds, byte_off, buf);
            let byte_stride = stride_u * 4;
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * byte_stride;
                *dst = i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            }
        });
    }
}

/// Reads `out.len()` bytes across potentially non-contiguous physical sub-ranges of `bounds`.
fn read_bounds_bytes(
    memory_manager: &crate::memory::MemoryManager,
    bounds: &crate::memory::BufferBounds,
    mut byte_off: u64,
    out: &mut [u8],
) -> bool {
    let mut written = 0usize;
    for i in 0..bounds.range.count() {
        let sub = bounds.range.get_sub_range(i);
        if byte_off >= sub.size() {
            byte_off -= sub.size();
            continue;
        }
        if sub.address() == PTE_UNMAPPED {
            return false;
        }
        let avail = (sub.size() - byte_off) as usize;
        let take = avail.min(out.len() - written);
        memory_manager.physical().read(
            sub.address().wrapping_add(byte_off),
            &mut out[written..written + take],
        );
        written += take;
        byte_off = 0;
        if written == out.len() {
            return true;
        }
    }
    false
}

/// Reads a storage-buffer descriptor from a compute uniform buffer spanning
/// potentially non-contiguous physical GPU pages.
fn read_compute_sb_descriptor_bounds(
    memory_manager: &crate::memory::MemoryManager,
    bounds: &crate::memory::BufferBounds,
    byte_off: u64,
) -> Option<SbDescriptor> {
    let mut bytes = [0u8; core::mem::size_of::<SbDescriptor>()];
    if !read_bounds_bytes(memory_manager, bounds, byte_off, &mut bytes) {
        return None;
    }
    let w = |i: usize| {
        u32::from_le_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ])
    };
    Some(SbDescriptor {
        address_low: w(0),
        address_high: w(1),
        size: w(2) as i32,
        padding: w(3) as i32,
    })
}

/// Writes a Maxwell compute QMD Release0/Release1 semaphore (with optional
/// 16-byte timestamp and reduction operation) to guest GPU memory.
#[allow(clippy::too_many_arguments)]
fn release_qmd_semaphore<R: Renderer>(
    context: &crate::gpu_context::GpuContext<R>,
    memory_manager: &crate::memory::MemoryManager,
    guest_writes: &GuestWriteJournal,
    address: u64,
    payload: i32,
    structure_size: super::compute_qmd_enums::StructureSize,
    reduction_enable: bool,
    reduction_op: super::compute_qmd_enums::ReductionOp,
    reduction_format: super::compute_qmd_enums::ReductionFormat,
) {
    use super::compute_qmd_enums::{ReductionFormat, ReductionOp, StructureSize};
    if let Some(sp_id) = crate::synchronization::try_decode_syncpt_shim(address) {
        context.create_host_sync_if_needed(semaphore_updater::syncpoint_sync_flags_for_frame(
            context.frame_number(),
        ));
        guest_writes.increment_syncpoint(context.synchronization(), sp_id);
        return;
    }
    if address == 0 || !memory_manager.is_mapped(address) {
        return;
    }
    memory_manager.mark_report_page(address);
    let final_val = if reduction_enable {
        // SAFETY: `address` was verified mapped above.
        let mem: i32 = unsafe { memory_manager.read_val(address, false) };
        let signed = matches!(reduction_format, ReductionFormat::Signed32);
        match reduction_op {
            ReductionOp::RedAdd => mem.wrapping_add(payload),
            ReductionOp::RedMin => {
                if signed {
                    mem.min(payload)
                } else {
                    (mem as u32).min(payload as u32) as i32
                }
            }
            ReductionOp::RedMax => {
                if signed {
                    mem.max(payload)
                } else {
                    (mem as u32).max(payload as u32) as i32
                }
            }
            ReductionOp::RedInc => {
                if (mem as u32) < (payload as u32) {
                    mem.wrapping_add(1)
                } else {
                    0
                }
            }
            ReductionOp::RedDec => {
                if (mem as u32) > 0 && (mem as u32) <= (payload as u32) {
                    mem.wrapping_sub(1)
                } else {
                    payload
                }
            }
            ReductionOp::RedAnd => mem & payload,
            ReductionOp::RedOr => mem | payload,
            ReductionOp::RedXor => mem ^ payload,
        }
    } else {
        payload
    };
    if matches!(structure_size, StructureSize::FourWords) {
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&final_val.to_le_bytes());
        buf[8..16].copy_from_slice(&context.get_timestamp().to_le_bytes());
        memory_manager.write_tracked_resource(address, &buf);
    } else {
        memory_manager.write_tracked_resource(address, &final_val.to_le_bytes());
    }
    // No structure is larger than 16 bytes.
    let released = u64::from(final_val as u32);
    guest_writes.record_semaphore_release(memory_manager, address, 16, released);
}

/// Returns whether `[page_va, page_va + 0x1010)` overlaps a TIC/TSC
/// descriptor pool at `pool_base` with inclusive maximum index `max_id`
/// (32 bytes per entry), covering any 16-byte release starting on `page_va`.
#[inline]
const fn page_in_descriptor_pool(page_va: u64, pool_base: u64, max_id: i32) -> bool {
    if pool_base == 0 || max_id < 0 {
        return false;
    }
    let byte_len = (max_id as u64 + 1).saturating_mul(32);
    let pool_end = pool_base.saturating_add(byte_len);
    page_va < pool_end && page_va.saturating_add(0x1010) > pool_base
}

/// Returns whether `[va, va + 16)` overlaps a TIC/TSC descriptor pool at
/// `pool_base` with inclusive maximum index `max_id` (32 bytes per entry).
#[inline]
const fn addr_in_descriptor_pool(va: u64, pool_base: u64, max_id: i32) -> bool {
    if pool_base == 0 || max_id < 0 {
        return false;
    }
    let byte_len = (max_id as u64 + 1).saturating_mul(32);
    let pool_end = pool_base.saturating_add(byte_len);
    va < pool_end && va.saturating_add(16) > pool_base
}

/// Writes an Ampere `NVC7C0_QMDV03_00` completion semaphore (Release0/1/2),
/// handling syncpoint shims, 32/64-bit payloads, reductions, and timestamps.
#[cfg(test)]
fn release_qmd_v3_semaphore<R: Renderer>(
    context: &crate::gpu_context::GpuContext<R>,
    memory_manager: &crate::memory::MemoryManager,
    guest_writes: &GuestWriteJournal,
    rel: super::compute_qmd::QmdV3Release,
) {
    if let Some(sp_id) = crate::synchronization::try_decode_syncpt_shim(rel.address) {
        context.create_host_sync_if_needed(semaphore_updater::syncpoint_sync_flags_for_frame(
            context.frame_number(),
        ));
        guest_writes.increment_syncpoint(context.synchronization(), sp_id);
        return;
    }
    if rel.address == 0 || !memory_manager.is_mapped(rel.address) {
        return;
    }
    memory_manager.mark_report_page(rel.address);
    release_qmd_v3_semaphore_write(
        context,
        memory_manager,
        guest_writes,
        rel,
        QmdV3ReleaseWriteMode::Tracked,
        None,
    );
}

/// Byte width written by a `QMDv3` completion semaphore release.
#[inline]
const fn qmd_v3_release_len(rel: super::compute_qmd::QmdV3Release) -> u64 {
    if rel.payload64 {
        if rel.structure_size == 0 { 16 } else { 8 }
    } else {
        match rel.structure_size {
            0 => 16,
            2 => 8,
            _ => 4,
        }
    }
}

/// Cached record of a `SingleBufPa` semaphore write that landed inside a
/// buffer's inline dirty span, allowing repeat releases to `[pa_start, pa_end)`
/// to skip `Buffer::precise_action` and redundant global FDG bumps while that
/// exact span remains pending in inline dirty and `!buf.is_bda_exposed()`.
#[derive(Clone, Copy)]
struct CachedRelDirtySpan {
    buf_uid: u64,
    fdg: u64,
    unmapped_seq: i32,
    pa_start: u64,
    pa_end: u64,
}

impl CachedRelDirtySpan {
    const EMPTY: Self = Self {
        buf_uid: 0,
        fdg: u64::MAX,
        unmapped_seq: 0,
        pa_start: 0,
        pa_end: 0,
    };
}

/// Writeback strategy chosen by [`ComputeClass::release_qmd_v3_semaphore_cached`].
enum QmdV3ReleaseWriteMode {
    /// Fallback path: translates `rel.address` and runs full tracked writeback.
    Tracked,
    /// Target sub-range does not overlap any GPU buffer or descriptor pool and
    /// does not straddle a 4 KiB page boundary.
    UntrackedPa(u64),
    /// Target sub-range lies strictly inside a single cached physical buffer
    /// without overlapping descriptor pools, textures, or a page boundary.
    SingleBufPa(u64, Arc<crate::memory::Buffer>),
}

/// Shared implementation for `QMDv3` semaphore payload evaluation and writeback.
/// Uses `write_report_pa` and `record_semaphore_release_pa` when the caller
/// resolved a single-page physical address, invoking `Buffer::precise_action`
/// directly on single-buffer hits without global `MemoryTracking` lock overhead.
fn release_qmd_v3_semaphore_write<R: Renderer>(
    context: &crate::gpu_context::GpuContext<R>,
    memory_manager: &crate::memory::MemoryManager,
    guest_writes: &GuestWriteJournal,
    rel: super::compute_qmd::QmdV3Release,
    write_mode: QmdV3ReleaseWriteMode,
    mut last_rel_dirty_spans: Option<&mut [CachedRelDirtySpan; 4]>,
) {
    let written_len = qmd_v3_release_len(rel);
    let mut write_sem = |data: &[u8]| match &write_mode {
        QmdV3ReleaseWriteMode::UntrackedPa(pa) => {
            memory_manager.physical().write_report_pa(*pa, data);
        }
        QmdV3ReleaseWriteMode::SingleBufPa(pa, buf) => {
            let len = data.len() as u64;
            let pa_end = pa.saturating_add(len);
            if buf.address() <= *pa && buf.end_address() >= pa_end {
                memory_manager.physical().write_report_pa(*pa, data);
                // Fast exit when the buffer has no GPU-modified range overlapping
                // `[pa, pa_end)` (single Acquire check on `has_modified_ranges`),
                // is not BDA-exposed, and `[pa, pa_end)` is already proven covered
                // by a live pending inline dirty span at unchanged `(fdg, unmapped_seq)`:
                // skips `ranges.clear` and redundant global FDG bumps.
                let already_covered = len > 0
                    && !buf.is_bda_exposed()
                    && !buf.is_modified(*pa, len)
                    && last_rel_dirty_spans.as_deref().is_some_and(|spans| {
                        let uid = buf.uid();
                        let cur_fdg = buf.force_dirty_gen();
                        let cur_unmapped = buf.unmapped_sequence();
                        buf.synced_fdg() != cur_fdg
                            && spans.iter().any(|s| {
                                s.buf_uid == uid
                                    && s.fdg == cur_fdg
                                    && s.unmapped_seq == cur_unmapped
                                    && s.pa_start <= *pa
                                    && s.pa_end >= pa_end
                            })
                            && buf.has_inline_dirty_overlapping(*pa, 1)
                            && (len == 1 || buf.has_inline_dirty_overlapping(pa_end - 1, 1))
                    });
                if !already_covered {
                    if !buf.precise_action(*pa, len, true) {
                        memory_manager.write_tracked_resource(rel.address, data);
                    } else if len > 0
                        && !buf.is_bda_exposed()
                        && buf.has_inline_dirty_overlapping(*pa, 1)
                        && (len == 1 || buf.has_inline_dirty_overlapping(pa_end - 1, 1))
                    {
                        if let Some(spans) = last_rel_dirty_spans.as_deref_mut() {
                            let entry = CachedRelDirtySpan {
                                buf_uid: buf.uid(),
                                fdg: buf.force_dirty_gen(),
                                unmapped_seq: buf.unmapped_sequence(),
                                pa_start: *pa,
                                pa_end,
                            };
                            let pos = spans
                                .iter()
                                .position(|s| {
                                    s.buf_uid == entry.buf_uid
                                        && s.pa_start == entry.pa_start
                                        && s.pa_end == entry.pa_end
                                })
                                .unwrap_or(spans.len() - 1);
                            spans[..=pos].rotate_right(1);
                            spans[0] = entry;
                        }
                    }
                }
            } else {
                memory_manager.write_tracked_resource(rel.address, data);
            }
        }
        QmdV3ReleaseWriteMode::Tracked => {
            memory_manager.write_tracked_resource(rel.address, data);
        }
    };
    let signed = rel.reduction_format == 1;
    let released = if rel.payload64 {
        let payload = u64::from(rel.payload_lo) | (u64::from(rel.payload_hi) << 32);
        let final_val = if rel.reduction_enable {
            // SAFETY: `rel.address` was verified mapped by the caller.
            let mem: u64 = unsafe { memory_manager.read_val(rel.address, false) };
            match rel.reduction_op {
                0 => mem.wrapping_add(payload),
                1 => {
                    if signed {
                        (mem as i64).min(payload as i64) as u64
                    } else {
                        mem.min(payload)
                    }
                }
                2 => {
                    if signed {
                        (mem as i64).max(payload as i64) as u64
                    } else {
                        mem.max(payload)
                    }
                }
                3 => {
                    if mem < payload {
                        mem.wrapping_add(1)
                    } else {
                        0
                    }
                }
                4 => {
                    if mem > 0 && mem <= payload {
                        mem.wrapping_sub(1)
                    } else {
                        payload
                    }
                }
                5 => mem & payload,
                6 => mem | payload,
                _ => mem ^ payload,
            }
        } else {
            payload
        };
        if rel.structure_size == 0 {
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&final_val.to_le_bytes());
            buf[8..16].copy_from_slice(&context.get_timestamp().to_le_bytes());
            write_sem(&buf);
        } else {
            write_sem(&final_val.to_le_bytes());
        }
        final_val
    } else {
        let payload = rel.payload_lo;
        let final_val = if rel.reduction_enable {
            // SAFETY: `rel.address` was verified mapped by the caller.
            let mem: u32 = unsafe { memory_manager.read_val(rel.address, false) };
            match rel.reduction_op {
                0 => mem.wrapping_add(payload),
                1 => {
                    if signed {
                        (mem as i32).min(payload as i32) as u32
                    } else {
                        mem.min(payload)
                    }
                }
                2 => {
                    if signed {
                        (mem as i32).max(payload as i32) as u32
                    } else {
                        mem.max(payload)
                    }
                }
                3 => {
                    if mem < payload {
                        mem.wrapping_add(1)
                    } else {
                        0
                    }
                }
                4 => {
                    if mem > 0 && mem <= payload {
                        mem.wrapping_sub(1)
                    } else {
                        payload
                    }
                }
                5 => mem & payload,
                6 => mem | payload,
                _ => mem ^ payload,
            }
        } else {
            payload
        };
        match rel.structure_size {
            0 => {
                let mut buf = [0u8; 16];
                buf[0..4].copy_from_slice(&final_val.to_le_bytes());
                buf[8..16].copy_from_slice(&context.get_timestamp().to_le_bytes());
                write_sem(&buf);
            }
            2 => {
                let mut buf = [0u8; 8];
                buf[0..4].copy_from_slice(&final_val.to_le_bytes());
                buf[4..8].copy_from_slice(&rel.payload_hi.to_le_bytes());
                write_sem(&buf);
            }
            _ => {
                write_sem(&final_val.to_le_bytes());
            }
        }
        u64::from(final_val)
    };
    match write_mode {
        QmdV3ReleaseWriteMode::UntrackedPa(pa) | QmdV3ReleaseWriteMode::SingleBufPa(pa, _) => {
            guest_writes.record_semaphore_release_pa(pa, written_len, released);
        }
        QmdV3ReleaseWriteMode::Tracked => {
            guest_writes.record_semaphore_release(
                memory_manager,
                rel.address,
                written_len,
                released,
            );
        }
    }
}

/// Decodes a little-endian 16-byte [`SbDescriptor`] from `bytes[..16]`.
#[inline]
const fn decode_sb_descriptor_le(bytes: &[u8]) -> SbDescriptor {
    let w0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let w1 = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let w2 = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let w3 = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    SbDescriptor {
        address_low: w0,
        address_high: w1,
        size: w2 as i32,
        padding: w3 as i32,
    }
}

/// Reads a storage-buffer descriptor directly from a contiguous physical address.
#[inline]
fn read_compute_sb_descriptor_phys(
    memory_manager: &crate::memory::MemoryManager,
    address: u64,
) -> SbDescriptor {
    let mut bytes = [0u8; core::mem::size_of::<SbDescriptor>()];
    memory_manager.physical().read(address, &mut bytes);
    decode_sb_descriptor_le(&bytes)
}

/// Whether `qmd` invalidates the shader data cache ahead of its dispatch.
const fn invalidates_shader_data_cache(qmd: &ComputeQmd) -> bool {
    if qmd.is_qmd_v3() {
        // `NVC7C0_QMDV03_00_INVALIDATE_SHADER_DATA_CACHE` is bit 189, in the word
        // that holds the dependent QMD pointer (bits 191..160) in older versions.
        qmd.dependent_qmd_pointer() & (1 << (189 - 160)) != 0
    } else {
        qmd.invalidate_shader_data_cache()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
    use crate::engine::test_utils::MockRenderer;
    use crate::graphics_config::GraphicsConfig;
    use crate::image::texture_bindings_manager::tests::bind_recording::RecordingRenderer;
    use crate::memory::memory_manager::PhysicalMemoryOps;
    use crate::memory::{MemoryManager, PteKind};
    use parking_lot::Mutex;
    use ryujinx_common::configuration::DirtyHacks;

    /// Flat byte-addressed physical memory backing.
    struct TestMem(Mutex<Vec<u8>>);

    impl PhysicalMemoryOps for TestMem {
        fn read(&self, pa: u64, data: &mut [u8]) {
            let m = self.0.lock();
            let s = pa as usize;
            data.copy_from_slice(&m[s..s + data.len()]);
        }
        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            self.read(pa, data);
        }
        fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let mut v = vec![0u8; size];
            self.read(pa, &mut v);
            v
        }
        fn write(&self, pa: u64, data: &[u8]) {
            let mut m = self.0.lock();
            let s = pa as usize;
            m[s..s + data.len()].copy_from_slice(data);
        }
        fn write_tracked_resource(&self, pa: u64, data: &[u8]) {
            self.write(pa, data);
        }
        fn write_untracked(&self, pa: u64, data: &[u8]) {
            self.write(pa, data);
        }
        fn write_with_redundancy_check(&self, pa: u64, data: &[u8]) -> bool {
            self.write(pa, data);
            true
        }
        fn is_mapped(&self, _pa: u64) -> bool {
            true
        }
    }

    fn make_engine() -> (ComputeClass<MockRenderer>, Arc<MemoryManager>) {
        make_engine_with(MockRenderer)
    }

    fn make_engine_with<R: Renderer + 'static>(
        renderer: R,
    ) -> (ComputeClass<R>, Arc<MemoryManager>) {
        let ctx = Arc::new(GpuContext::new(
            renderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));
        let mm = MemoryManager::new(Box::new(TestMem(Mutex::new(vec![0u8; 0x10000]))));
        // Identity-map GPU VA 0x1000..0x11000 -> PA 0x0000..0x10000.
        mm.map(0, 0x1000, 0x10000, PteKind::Pitch);
        let mm = Arc::new(mm);
        channel.bind_memory(Arc::clone(&mm));
        (ComputeClass::new(ctx, channel), mm)
    }

    #[test]
    fn computed_texture_handles_use_the_dispatched_program() {
        use crate::image::texture_bindings_manager::CbufWordReader;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::{BufferCache, BufferManager};
        use ryujinx_graphics_shader::descriptors::TextureDescriptor;
        use ryujinx_graphics_shader::enums::{
            SamplerType, TextureFormat, TextureHandleType, TextureUsageFlags,
        };
        use ryujinx_graphics_shader::program::ShaderProgramInfo;
        use ryujinx_graphics_shader::texture_handle::pack_offsets;
        use ryujinx_graphics_shader::translation::handle_expr::HandleNode;

        let (renderer, phys, context) = make_test_deps(0x10000);
        let memory_manager = MemoryManager::new(Box::new(Arc::clone(&phys)));
        memory_manager.map(0x4000, 0x1000, 0x1000, PteKind::Pitch);
        let mut buffer_cache = BufferCache::new(renderer, Arc::clone(&phys), context);
        let mut buffer_manager = BufferManager::new();
        buffer_manager.set_compute_uniform_buffer(
            &mut buffer_cache,
            &memory_manager,
            4,
            0x1000,
            0x100,
        );
        phys.write_untracked(0x4084, &0x1234_u32.to_le_bytes());

        let expr = HandleExpr::new(vec![HandleNode::Cbuf {
            slot: 4,
            offset: 0x21,
        }])
        .unwrap();
        let texture = TextureDescriptor {
            handle_expr: Some(Arc::new(expr.clone())),
            ..TextureDescriptor::new(
                2,
                0,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                0,
                pack_offsets(0, 0, TextureHandleType::Computed),
                1,
                false,
                TextureUsageFlags::empty(),
            )
        };
        let info = ShaderProgramInfo {
            textures: vec![texture],
            ..ShaderProgramInfo::default()
        };
        let shaders = [Some(CachedShaderStage::new(Some(info), None, None))];
        let mut page_cache = PersistentComputeCbufPageCache::new();
        let reader = ComputeCbufReader::new(
            &buffer_manager,
            &memory_manager,
            &shaders,
            u32::MAX,
            &mut page_cache,
        );

        assert_eq!(reader.handle_expr(0, 0), Some(&expr));
        assert_eq!(reader.handle_expr(0, 1), None);
        assert_eq!(reader.handle_expr(1, 0), None);

        assert_eq!(reader.read_word(0, 4, 0x21), 0x1234);
        assert_eq!(reader.word_address(0, 4, 0x21), Some(0x4084));
        assert_eq!(reader.word_address(0, 4, 0x3f), Some(0x40fc));
        for (slot, word) in [(4, 0x40), (4, -1), (3, 0), (-1, 0), (17, 0)] {
            assert_eq!(reader.word_address(0, slot, word), None);
        }
    }

    #[test]
    fn stamp_of_the_constant_buffers_advances_when_another_one_is_bound() {
        use crate::image::texture_bindings_manager::CbufWordReader;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::{BufferCache, BufferManager};

        let (renderer, phys, context) = make_test_deps(0x10000);
        let memory_manager = MemoryManager::new(Box::new(Arc::clone(&phys)));
        memory_manager.map(0x4000, 0x1000, 0x2000, PteKind::Pitch);
        let mut buffer_cache = BufferCache::new(renderer, Arc::clone(&phys), context);
        let mut buffer_manager = BufferManager::new();
        let mut bind = |slot, gpu_va, size| {
            buffer_manager.set_compute_uniform_buffer(
                &mut buffer_cache,
                &memory_manager,
                slot,
                gpu_va,
                size,
            );
            let mut page_cache = PersistentComputeCbufPageCache::new();
            let reader = ComputeCbufReader::new(
                &buffer_manager,
                &memory_manager,
                &[],
                u32::MAX,
                &mut page_cache,
            );
            let stamp = reader.bindings_stamp();
            let generation = buffer_manager.compute_uniform_buffer_generation();
            assert_eq!(stamp, Some((generation, 0)));
            stamp
        };

        let mut stamps = Vec::new();
        for (slot, gpu_va, size) in [
            (2, 0x1000, 0x100),
            (2, 0x2000, 0x100),
            (2, 0x2000, 0x200),
            (3, 0x1000, 0x100),
            (2, 0, 0),
        ] {
            let stamp = bind(slot, gpu_va, size);
            assert!(!stamps.contains(&stamp));
            assert_eq!(bind(slot, gpu_va, size), stamp);
            stamps.push(stamp);
        }
    }

    fn off(byte_offset: usize) -> i32 {
        i32::try_from(byte_offset).expect("register offset fits i32")
    }

    #[test]
    fn plain_register_write_is_a_state_store() {
        let (mut engine, _mm) = make_engine();
        let offset = off(core::mem::offset_of!(ComputeClassState, send_pcas_a));
        assert_eq!(engine.write(offset, 0x1234), ComputeClassAction::None);
        assert_eq!(engine.read(offset), 0x1234);
    }

    /// `WaitForIdle` always invalidates the shader data cache of the host, while
    /// `InvalidateShaderCaches` and `InvalidateShaderCachesNoWfi` only do so for
    /// the data and constant caches.
    #[test]
    fn shader_cache_invalidate_writes_reach_the_pipeline() {
        let (mut engine, _mm) = make_engine_with(RecordingRenderer::new());
        let ctx = Arc::clone(&engine.context);

        assert_eq!(engine.write(0x0110, 0), ComputeClassAction::None);
        assert_eq!(ctx.renderer().take_data_cache_invalidates(), 1);

        for offset in [0x021c, 0x1698] {
            for (argument, invalidates) in [
                // The data cache, the constant cache, and all caches.
                (1 << 4, 1),
                (1 << 12, 1),
                (0x1011, 1),
                // Nothing, the instruction cache, locks, and flushing.
                (0, 0),
                (1, 0),
                (1 << 1, 0),
                (1 << 2, 0),
            ] {
                assert_eq!(engine.write(offset, argument), ComputeClassAction::None);
                assert_eq!(engine.read(offset), argument);
                assert_eq!(
                    ctx.renderer().take_data_cache_invalidates(),
                    invalidates,
                    "offset={offset:#x} argument={argument:#x}",
                );
            }
        }
    }

    /// The bit that invalidates the shader data cache is at a different place in
    /// `QMDv3`, where the old place has another meaning, and the other way around.
    #[test]
    fn qmd_shader_data_cache_invalidate_depends_on_the_version() {
        const BIT_189: (usize, i32) = (5, 1 << 29);
        const BIT_253: (usize, i32) = (7, 1 << 29);
        for (major_version, (word, bit), expected) in [
            (1, BIT_189, false),
            (1, BIT_253, true),
            (3, BIT_189, true),
            (3, BIT_253, false),
        ] {
            let mut words = [0; 64];
            words[18] = major_version << 4;
            assert!(!invalidates_shader_data_cache(&ComputeQmd::from_words(
                words
            )));
            words[word] |= bit;
            assert_eq!(
                invalidates_shader_data_cache(&ComputeQmd::from_words(words)),
                expected,
                "version={major_version} word={word}",
            );
        }
    }

    /// A scheduled QMD invalidates the shader data cache if it asks for that,
    /// even if it has no program.
    #[test]
    fn scheduled_qmd_invalidates_the_shader_data_cache() {
        use crate::image::sampler_pool_cache::SamplerPoolCache;
        use crate::image::texture_cache::TextureCache;
        use crate::image::texture_manager::TextureManager;
        use crate::image::texture_pool_cache::TexturePoolCache;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;
        use crate::memory::{BufferCache, BufferManager};
        use crate::shader::ShaderCache;

        const QMD_VA: u64 = 0x2000;

        let ctx = Arc::new(GpuContext::new(
            RecordingRenderer::new(),
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let (buffer_renderer, phys, buffer_ctx) = make_test_deps(0x10000);
        let mm = Arc::new(MemoryManager::new(Box::new(Arc::clone(&phys))));
        mm.map(0x4000, QMD_VA, 0x1000, PteKind::Pitch);
        let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));
        channel.bind_memory(Arc::clone(&mm));
        let mut engine = ComputeClass::new(Arc::clone(&ctx), channel);
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, send_pcas_a)),
            (QMD_VA >> 8) as i32,
        );

        let guest_writes = GuestWriteJournal::default();
        let mut deps = StateUpdaterDeps {
            context: &ctx,
            memory_manager: &mm,
            physical_memory: &phys,
            buffer_manager: &mut BufferManager::new(),
            buffer_cache: &mut BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx),
            texture_manager: &mut TextureManager::new(),
            texture_cache: &mut TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys)),
            texture_pool_cache: &mut TexturePoolCache::new(Arc::clone(&ctx)),
            sampler_pool_cache: &mut SamplerPoolCache::new(Arc::clone(&ctx)),
            shader_cache: &mut ShaderCache::new(
                Arc::clone(&ctx),
                Arc::new(RecordingRenderer::new()),
            ),
            support_buffer_updater: &mut SupportBufferUpdater::new(),
            guest_writes: &guest_writes,
        };
        for (invalidate, expected) in [(0, 0), (1 << 29, 1)] {
            let mut words = [0; 64];
            words[5] = invalidate;
            words[18] = 3 << 4;
            phys.write_untracked(0x4000, &ComputeQmd::from_words(words).to_le_bytes());
            engine.dispatch_pcas2(2, &mut deps);
            assert_eq!(ctx.renderer().take_data_cache_invalidates(), expected);
        }
    }

    /// What the semaphores of a QMD do is no reason for another channel that waits for
    /// them to search all buffers for guest writes again.
    #[test]
    fn qmd_v3_syncpoint_shim_release_preserves_guest_write_journal() {
        use super::super::compute_qmd::QmdV3Release;
        use super::super::compute_qmd_enums::{ReductionFormat, ReductionOp, StructureSize};
        use crate::memory::BufferCache;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::synchronization::SYNCPT_SHIM_BASE;

        const ID: u32 = 5;
        const SHIM: u64 = SYNCPT_SHIM_BASE + ID as u64 * 0x1000;
        const VA: u64 = 0x2000;
        const PA: u64 = 0x4000;

        let ctx = GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        );
        let (renderer, phys, buffer_ctx) = make_test_deps(0x10000);
        let release_v3 = |mm: &MemoryManager, journal: &GuestWriteJournal, address| {
            let release = QmdV3Release {
                address,
                payload_lo: 7,
                payload_hi: 0,
                reduction_op: 0,
                reduction_format: 0,
                reduction_enable: false,
                payload64: false,
                structure_size: 1,
            };
            release_qmd_v3_semaphore(&ctx, mm, journal, release);
        };
        let release_v1 = |mm: &MemoryManager, journal: &GuestWriteJournal, address| {
            release_qmd_semaphore(
                &ctx,
                mm,
                journal,
                address,
                7,
                StructureSize::OneWord,
                false,
                ReductionOp::RedAdd,
                ReductionFormat::Unsigned32,
            );
        };
        let releases: [&dyn Fn(&MemoryManager, &GuestWriteJournal, u64); 2] =
            [&release_v3, &release_v1];
        for release in releases {
            let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
            mm.map(PA, VA, 0x1000, PteKind::Pitch);
            let cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), buffer_ctx.clone());
            let journal = GuestWriteJournal::default();
            let sync = ctx.synchronization();
            // Whatever there was before the first wait could have been anyone.
            journal.increment_syncpoint(sync, ID);
            journal.note_syncpoint_wait(sync, ID);
            let searched = journal.prepare_bda_sync(&ctx, &cache);
            let is_covered = || {
                journal.advance_sequence(&ctx);
                journal.prepare_bda_sync(&ctx, &cache) == searched
            };

            let before = sync.get_syncpoint_value(ID);
            let seq_before = ctx.sequence_number();
            release(&mm, &journal, SHIM);
            assert_eq!(ctx.sequence_number(), seq_before);
            assert_eq!(sync.get_syncpoint_value(ID), before + 1);
            journal.note_syncpoint_wait(sync, ID);
            assert!(is_covered(), "syncpoint");

            assert!(!mm.is_report_page(PA));
            let seq_before = ctx.sequence_number();
            release(&mm, &journal, VA);
            assert_eq!(ctx.sequence_number(), seq_before);
            assert_eq!(mm.get_span(VA, 4, false), [7, 0, 0, 0]);
            assert!(mm.is_report_page(PA));
            journal.note_semaphore_acquire(&mm, VA, 7);
            assert!(is_covered(), "semaphore");

            // Whereas this is the CPU.
            sync.increment_syncpoint(ID);
            journal.note_syncpoint_wait(sync, ID);
            assert!(!is_covered());
        }
    }

    /// Same for `SET_REPORT_SEMAPHORE_D`, whatever it writes.
    #[test]
    fn legacy_report_semaphore_release_preserves_guest_write_journal() {
        use crate::image::sampler_pool_cache::SamplerPoolCache;
        use crate::image::texture_cache::TextureCache;
        use crate::image::texture_manager::TextureManager;
        use crate::image::texture_pool_cache::TexturePoolCache;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;
        use crate::memory::{BufferCache, BufferManager};
        use crate::shader::ShaderCache;

        const VA: u64 = 0x2000;
        const ONE_WORD: i32 = 1 << 28;
        const ADD: i32 = 1 << 3;

        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let (buffer_renderer, phys, buffer_ctx) = make_test_deps(0x10000);
        let mm = Arc::new(MemoryManager::new(Box::new(Arc::clone(&phys))));
        mm.map(0x4000, VA, 0x1000, PteKind::Pitch);
        let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));
        channel.bind_memory(Arc::clone(&mm));
        let mut engine = ComputeClass::new(Arc::clone(&ctx), channel);
        engine.write(0x1b04, VA as i32);
        engine.write(0x1b08, 7);

        let journal = GuestWriteJournal::default();
        let mut deps = StateUpdaterDeps {
            context: &ctx,
            memory_manager: &mm,
            physical_memory: &phys,
            buffer_manager: &mut BufferManager::new(),
            buffer_cache: &mut BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx),
            texture_manager: &mut TextureManager::new(),
            texture_cache: &mut TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys)),
            texture_pool_cache: &mut TexturePoolCache::new(Arc::clone(&ctx)),
            sampler_pool_cache: &mut SamplerPoolCache::new(Arc::clone(&ctx)),
            shader_cache: &mut ShaderCache::new(Arc::clone(&ctx), Arc::new(MockRenderer)),
            support_buffer_updater: &mut SupportBufferUpdater::new(),
            guest_writes: &journal,
        };
        let searched = journal.prepare_bda_sync(&ctx, deps.buffer_cache);
        // Four words, one word, and what was there before added to either.
        for (argument, value) in [(0, 7), (ONE_WORD, 7), (ONE_WORD | ADD, 14), (ADD, 21)] {
            assert_eq!(
                engine.write(0x1b0c, argument),
                ComputeClassAction::ReportLegacySemaphore(argument)
            );
            let seq_before = ctx.sequence_number();
            engine.report_legacy_semaphore(argument, &mut deps);
            assert_eq!(ctx.sequence_number(), seq_before);
            assert_eq!(mm.get_span(VA, 4, false), [value as u8, 0, 0, 0]);
            journal.note_semaphore_acquire(&mm, VA, value);
            journal.advance_sequence(&ctx);
            assert_eq!(
                journal.prepare_bda_sync(&ctx, deps.buffer_cache),
                searched,
                "{argument:#x}"
            );
        }

        // Whereas this is the CPU.
        mm.write(VA, &[22]);
        journal.note_semaphore_acquire(&mm, VA, 22);
        journal.advance_sequence(&ctx);
        let current = ctx.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&ctx, deps.buffer_cache), current);
    }

    #[test]
    fn send_signaling_pcas_b_returns_action() {
        let (mut engine, _mm) = make_engine();
        let offset = off(core::mem::offset_of!(
            ComputeClassState,
            send_signaling_pcas_b
        ));
        assert_eq!(
            engine.write(offset, 0),
            ComputeClassAction::SendSignalingPcasB
        );
    }

    /// The C# `LaunchDma` -> `LoadInlineData` inline-copy path through the
    /// compute register file: program a 8-byte linear transfer, push two data
    /// words, and observe the bytes in guest memory.
    #[test]
    fn launch_dma_then_inline_data_copies_to_guest_memory() {
        let (mut engine, mm) = make_engine();

        let dst_va = 0x2000_u64;
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, offset_out_upper)),
            0,
        );
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, offset_out)),
            dst_va as i32,
        );
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, line_length_in)),
            8,
        );
        engine.write(off(core::mem::offset_of!(ComputeClassState, line_count)), 1);

        // LaunchDma with linear layout (bit 0).
        assert_eq!(
            engine.write(off(core::mem::offset_of!(ComputeClassState, launch_dma)), 1),
            ComputeClassAction::None
        );

        // Two words through the fast block path (the GPFIFO fast-i2m route).
        engine.load_inline_data(&[0x44332211, 0x08070605_i32]);

        assert_eq!(
            mm.get_span(dst_va, 8, false),
            vec![0x11, 0x22, 0x33, 0x44, 0x05, 0x06, 0x07, 0x08],
        );
    }

    /// The word-at-a-time inline-data register path
    /// (C# `LoadInlineData(int)`).
    #[test]
    fn load_inline_data_register_writes_single_words() {
        let (mut engine, mm) = make_engine();

        let dst_va = 0x3000_u64;
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, offset_out)),
            dst_va as i32,
        );
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, line_length_in)),
            4,
        );
        engine.write(off(core::mem::offset_of!(ComputeClassState, line_count)), 1);
        engine.write(off(core::mem::offset_of!(ComputeClassState, launch_dma)), 1);

        engine.write(
            off(core::mem::offset_of!(ComputeClassState, load_inline_data)),
            0x0D0C0B0A,
        );

        assert_eq!(mm.get_span(dst_va, 4, false), vec![0x0A, 0x0B, 0x0C, 0x0D]);
    }

    #[test]
    fn compute_cbuf_reader_caches_four_host_backing_pages_and_matches_fallback() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::image::texture_bindings_manager::CbufWordReader;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::{BufferCache, BufferManager};

        struct LinearBackedPhys {
            backing: Vec<u8>,
            page_map: HashMap<u64, u64>,
            expose_backing: bool,
            read_calls: Arc<AtomicUsize>,
            translate_calls: Arc<AtomicUsize>,
        }

        impl PhysicalMemoryOps for LinearBackedPhys {
            fn read(&self, pa: u64, data: &mut [u8]) {
                self.read_calls.fetch_add(1, Ordering::Relaxed);
                let mut off = 0usize;
                while off < data.len() {
                    let cur = pa.wrapping_add(off as u64);
                    let page_off = (cur & (COMPUTE_CBUF_PAGE_SIZE - 1)) as usize;
                    let chunk =
                        ((COMPUTE_CBUF_PAGE_SIZE as usize) - page_off).min(data.len() - off);
                    if let Some(&bp) = self.page_map.get(&(cur / COMPUTE_CBUF_PAGE_SIZE)) {
                        let base = (bp as usize) * (COMPUTE_CBUF_PAGE_SIZE as usize) + page_off;
                        data[off..off + chunk].copy_from_slice(&self.backing[base..base + chunk]);
                    } else {
                        data[off..off + chunk].fill(0);
                    }
                    off += chunk;
                }
            }
            fn read_tracked(&self, pa: u64, data: &mut [u8]) {
                self.read(pa, data);
            }
            fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut out = vec![0u8; size];
                self.read(pa, &mut out);
                out
            }
            fn write(&self, _pa: u64, _data: &[u8]) {}
            fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
            fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
            fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
                false
            }
            fn is_mapped(&self, pa: u64) -> bool {
                self.page_map.contains_key(&(pa / COMPUTE_CBUF_PAGE_SIZE))
            }
            fn backing_host_info(&self) -> Option<(usize, usize)> {
                self.expose_backing
                    .then_some((self.backing.as_ptr() as usize, self.backing.len()))
            }
            fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
                self.translate_calls.fetch_add(1, Ordering::Relaxed);
                let bp = *self.page_map.get(&(pa / COMPUTE_CBUF_PAGE_SIZE))?;
                Some(bp * COMPUTE_CBUF_PAGE_SIZE + (pa & (COMPUTE_CBUF_PAGE_SIZE - 1)))
            }
        }

        // Map 5 distinct 4 KiB pages into non-adjacent backing frames so CB slots
        // 0..=3 each reside on their own page and CB 3 spans two pages (0x2000 B).
        let mut backing = vec![0u8; 8 * COMPUTE_CBUF_PAGE_SIZE as usize];
        let mut page_map = HashMap::new();
        for (idx, (cpu_page, back_page)) in [(1u64, 5u64), (2, 1), (3, 6), (4, 2), (5, 7)]
            .into_iter()
            .enumerate()
        {
            page_map.insert(cpu_page, back_page);
            let base = (back_page as usize) * (COMPUTE_CBUF_PAGE_SIZE as usize);
            for w in 0..(COMPUTE_CBUF_PAGE_SIZE as usize / 4) {
                let val = (((idx as i32) + 1) << 20) | (w as i32);
                backing[base + w * 4..base + w * 4 + 4].copy_from_slice(&val.to_le_bytes());
            }
        }

        for expose_backing in [true, false] {
            let (renderer, dummy_phys, context) = make_test_deps(0x10000);
            let read_calls = Arc::new(AtomicUsize::new(0));
            let translate_calls = Arc::new(AtomicUsize::new(0));
            let phys = LinearBackedPhys {
                backing: backing.clone(),
                page_map: page_map.clone(),
                expose_backing,
                read_calls: Arc::clone(&read_calls),
                translate_calls: Arc::clone(&translate_calls),
            };
            let memory_manager = MemoryManager::new(Box::new(phys));
            for i in 0..5u64 {
                memory_manager.map(
                    (i + 1) * COMPUTE_CBUF_PAGE_SIZE,
                    (i + 1) * COMPUTE_CBUF_PAGE_SIZE,
                    COMPUTE_CBUF_PAGE_SIZE,
                    PteKind::Pitch,
                );
            }
            let mut buffer_cache = BufferCache::new(renderer, dummy_phys, context);
            let mut buffer_manager = BufferManager::new();
            buffer_manager.set_compute_uniform_buffer(
                &mut buffer_cache,
                &memory_manager,
                0,
                COMPUTE_CBUF_PAGE_SIZE,
                COMPUTE_CBUF_PAGE_SIZE,
            );
            buffer_manager.set_compute_uniform_buffer(
                &mut buffer_cache,
                &memory_manager,
                1,
                2 * COMPUTE_CBUF_PAGE_SIZE,
                COMPUTE_CBUF_PAGE_SIZE,
            );
            buffer_manager.set_compute_uniform_buffer(
                &mut buffer_cache,
                &memory_manager,
                2,
                3 * COMPUTE_CBUF_PAGE_SIZE,
                COMPUTE_CBUF_PAGE_SIZE,
            );
            buffer_manager.set_compute_uniform_buffer(
                &mut buffer_cache,
                &memory_manager,
                3,
                4 * COMPUTE_CBUF_PAGE_SIZE,
                2 * COMPUTE_CBUF_PAGE_SIZE,
            );

            let mut page_cache = PersistentComputeCbufPageCache::new();
            let reader = ComputeCbufReader::new(
                &buffer_manager,
                &memory_manager,
                &[],
                u32::MAX,
                &mut page_cache,
            );
            // Warm all 4 CB slots in the 8-slot page cache.
            for slot in 0..4i32 {
                assert_eq!(reader.read_word(0, slot, 7), ((slot + 1) << 20) | 7);
            }
            let translates_after_warm = translate_calls.load(Ordering::Relaxed);
            // Repeated reads across all 4 slots must hit the 4-way cache with
            // zero additional page translations and zero `physical().read()` calls.
            for rep in 0..8i32 {
                for slot in 0..4i32 {
                    let word = 10 + rep * 17;
                    assert_eq!(reader.read_word(0, slot, word), ((slot + 1) << 20) | word);
                }
            }
            if expose_backing {
                assert_eq!(translates_after_warm, 4);
                assert_eq!(translate_calls.load(Ordering::Relaxed), 4);
                assert_eq!(read_calls.load(Ordering::Relaxed), 0);
            }

            // Strided read crossing a 4 KiB page boundary inside CB slot 3.
            let mut strided = [0i32; 4];
            reader.read_words_strided(0, 3, 1022, 2, &mut strided);
            assert_eq!(
                strided,
                [
                    (4 << 20) | 0x3FE,
                    (5 << 20),
                    (5 << 20) | 0x2,
                    (5 << 20) | 0x4
                ]
            );
            // Out-of-bounds slot and offset return 0 cleanly.
            assert_eq!(reader.read_word(0, -1, 0), 0);
            assert_eq!(reader.read_word(0, 0, 2048), 0);
            if expose_backing {
                assert_eq!(read_calls.load(Ordering::Relaxed), 0);
            }
        }
    }

    #[test]
    fn compute_tex_and_img_cb_masks_split_and_feed_used_cb_mask() {
        use crate::image::texture_bindings_manager::CbufWordReader;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::{BufferCache, BufferManager};
        use crate::shader::{GpuChannelComputeState, ShaderSpecializationState};
        use ryujinx_graphics_gal::{Program, ProgramLinkStatus};
        use ryujinx_graphics_shader::descriptors::{BufferDescriptor, TextureDescriptor};
        use ryujinx_graphics_shader::enums::{
            SamplerType, TextureFormat, TextureHandleType, TextureUsageFlags,
        };
        use ryujinx_graphics_shader::program::ShaderProgramInfo;
        use ryujinx_graphics_shader::texture_handle::{pack_offsets, pack_slots};

        struct DummyProg;
        impl Program for DummyProg {
            fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
                ProgramLinkStatus::Success
            }
            fn get_binary(&self) -> Vec<u8> {
                Vec::new()
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
        }

        // Texture handle in CB 2, storage-image handle in CB 4, UBO in CB 0, SSBO desc in CB 1.
        let tex = TextureDescriptor::new(
            0,
            0,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            pack_slots(2, 2),
            pack_offsets(0, 0, TextureHandleType::CombinedSampler),
            1,
            false,
            TextureUsageFlags::empty(),
        );
        let img = TextureDescriptor::new(
            1,
            0,
            SamplerType::TEXTURE_2D,
            TextureFormat::Unknown,
            pack_slots(4, 4),
            pack_offsets(4, 0, TextureHandleType::CombinedSampler),
            1,
            false,
            TextureUsageFlags::IMAGE_STORE,
        );
        let info = ShaderProgramInfo {
            c_buffers: vec![BufferDescriptor::new(0, 0, 0)],
            s_buffers: vec![BufferDescriptor::with_storage(
                0,
                0,
                0,
                1,
                8,
                BufferUsageFlags::empty(),
            )],
            textures: vec![tex],
            images: vec![img],
            ..ShaderProgramInfo::default()
        };
        let stage = CachedShaderStage::new(Some(info), None, None);
        let spec = ShaderSpecializationState::new_compute(&GpuChannelComputeState::default());
        let prog = CachedShaderProgram::new(Arc::new(DummyProg), spec, vec![Some(stage)]);

        let (tex_mask, img_mask) = compute_tex_and_img_cb_slot_masks(&prog, 2);
        assert_eq!(tex_mask, 1u32 << 2);
        assert_eq!(img_mask, 1u32 << 4);
        assert_eq!(
            compute_qmd_v3_used_cb_mask(&prog, tex_mask, img_mask),
            (1u8 << 0) | (1u8 << 1) | (1u8 << 2) | (1u8 << 4)
        );
        assert_eq!(compute_qmd_v3_used_cb_mask(&prog, u32::MAX, img_mask), 0xFF);
        assert_eq!(compute_qmd_v3_used_cb_mask(&prog, tex_mask, u32::MAX), 0xFF);

        // Verify ComputeCbufReader isolates texture vs image stamps across CB 2 and CB 4 updates.
        let (renderer, phys, context) = make_test_deps(0x10000);
        let mm = MemoryManager::new(Box::new(Arc::clone(&phys)));
        mm.map(0x4000, 0x1000, 0x4000, PteKind::Pitch);
        let mut bc = BufferCache::new(renderer, phys, context);
        let mut bm = BufferManager::new();
        bm.set_compute_uniform_buffer(&mut bc, &mm, 2, 0x1000, 0x100);
        bm.set_compute_uniform_buffer(&mut bc, &mm, 4, 0x2000, 0x100);
        let mut page_cache = PersistentComputeCbufPageCache::new();
        let r0 = ComputeCbufReader::new_with_cache(
            &bm,
            &mm,
            &prog.shaders,
            tex_mask,
            img_mask,
            None,
            &mut page_cache,
        );
        let tex_s0 = r0.bindings_stamp_for_stage(0);
        let img_s0 = r0.bindings_stamp_for_image_stage(0);

        // Mutating CB 4 (image handle CB) changes ONLY the image stamp, not the texture stamp.
        bm.set_compute_uniform_buffer(&mut bc, &mm, 4, 0x3000, 0x100);
        let r1 = ComputeCbufReader::new_with_cache(
            &bm,
            &mm,
            &prog.shaders,
            tex_mask,
            img_mask,
            None,
            &mut page_cache,
        );
        assert_eq!(r1.bindings_stamp_for_stage(0), tex_s0);
        assert_ne!(r1.bindings_stamp_for_image_stage(0), img_s0);
    }

    #[test]
    fn sb_snap_two_way_lru_retains_two_shaders_and_evicts_lru() {
        let mut ways = [10u32, 20];
        // Hit on way 1 promotes 20 to MRU: [20, 10].
        promote_sb_snap_way(&mut ways, 1);
        assert_eq!(ways, [20, 10]);
        // Miss rotates LRU victim (10 at index 1) into slot 0 for overwrite: [10, 20].
        promote_sb_snap_way(&mut ways, SB_SNAP_WAYS - 1);
        ways[0] = 30;
        assert_eq!(ways, [30, 20]);
    }

    #[test]
    fn persistent_compute_cbuf_page_cache_reuses_across_dispatches_and_invalidates_on_slot_or_cpu_remap()
     {
        use crate::image::texture_bindings_manager::CbufWordReader;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::{BufferCache, BufferManager};
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

        struct RemappableState {
            backing: Vec<u8>,
            page_map: parking_lot::RwLock<HashMap<u64, u64>>,
            cpu_remap_gen: AtomicU64,
            translate_calls: AtomicUsize,
        }

        struct RemappableBackedPhys(Arc<RemappableState>);

        impl PhysicalMemoryOps for RemappableBackedPhys {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let map = self.0.page_map.read();
                let mut off = 0usize;
                while off < data.len() {
                    let cur = pa + off as u64;
                    let page_off = (cur & (COMPUTE_CBUF_PAGE_SIZE - 1)) as usize;
                    let chunk =
                        ((COMPUTE_CBUF_PAGE_SIZE as usize) - page_off).min(data.len() - off);
                    if let Some(&bp) = map.get(&(cur / COMPUTE_CBUF_PAGE_SIZE)) {
                        let base = (bp as usize) * (COMPUTE_CBUF_PAGE_SIZE as usize) + page_off;
                        data[off..off + chunk].copy_from_slice(&self.0.backing[base..base + chunk]);
                    } else {
                        data[off..off + chunk].fill(0);
                    }
                    off += chunk;
                }
            }
            fn read_tracked(&self, pa: u64, data: &mut [u8]) {
                self.read(pa, data);
            }
            fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut out = vec![0u8; size];
                self.read(pa, &mut out);
                out
            }
            fn write(&self, _pa: u64, _data: &[u8]) {}
            fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
            fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
            fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
                false
            }
            fn is_mapped(&self, pa: u64) -> bool {
                self.0
                    .page_map
                    .read()
                    .contains_key(&(pa / COMPUTE_CBUF_PAGE_SIZE))
            }
            fn backing_host_info(&self) -> Option<(usize, usize)> {
                Some((self.0.backing.as_ptr() as usize, self.0.backing.len()))
            }
            fn cpu_remap_generation(&self) -> u64 {
                self.0.cpu_remap_gen.load(Ordering::Acquire)
            }
            fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
                self.0.translate_calls.fetch_add(1, Ordering::Relaxed);
                let bp = *self.0.page_map.read().get(&(pa / COMPUTE_CBUF_PAGE_SIZE))?;
                Some(bp * COMPUTE_CBUF_PAGE_SIZE + (pa & (COMPUTE_CBUF_PAGE_SIZE - 1)))
            }
        }

        let mut backing = vec![0u8; 8 * COMPUTE_CBUF_PAGE_SIZE as usize];
        for bp in 0..8usize {
            let base = bp * (COMPUTE_CBUF_PAGE_SIZE as usize);
            for w in 0..(COMPUTE_CBUF_PAGE_SIZE as usize / 4) {
                let val = (((bp as i32) + 1) << 20) | (w as i32);
                backing[base + w * 4..base + w * 4 + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        let mut init_map = HashMap::new();
        init_map.insert(1, 0);
        init_map.insert(2, 1);
        init_map.insert(3, 2);
        init_map.insert(4, 3);
        init_map.insert(5, 4);

        let (renderer, dummy_phys, context) = make_test_deps(0x10000);
        let state = Arc::new(RemappableState {
            backing,
            page_map: parking_lot::RwLock::new(init_map),
            cpu_remap_gen: AtomicU64::new(1),
            translate_calls: AtomicUsize::new(0),
        });
        let backing_host = Some((state.backing.as_ptr() as usize, state.backing.len()));
        let mm = MemoryManager::new(Box::new(RemappableBackedPhys(Arc::clone(&state))));
        for p in 1..=5u64 {
            mm.map(
                p * COMPUTE_CBUF_PAGE_SIZE,
                p * COMPUTE_CBUF_PAGE_SIZE,
                COMPUTE_CBUF_PAGE_SIZE,
                PteKind::Pitch,
            );
        }
        let mut bc = BufferCache::new(renderer, dummy_phys, context);
        let mut bm = BufferManager::new();
        for slot in 0..4usize {
            bm.set_compute_uniform_buffer(
                &mut bc,
                &mm,
                slot,
                ((slot as u64) + 1) * COMPUTE_CBUF_PAGE_SIZE,
                COMPUTE_CBUF_PAGE_SIZE,
            );
        }

        let mut page_cache = PersistentComputeCbufPageCache::new();

        // Dispatch 1: warms 4 slots -> 4 `translate_to_backing_pa` calls.
        page_cache.prepare(&bm, &mm, backing_host);
        {
            let reader = ComputeCbufReader::new_with_cache(
                &bm,
                &mm,
                &[],
                u32::MAX,
                u32::MAX,
                backing_host,
                &mut page_cache,
            );
            for slot in 0..4i32 {
                assert_eq!(reader.read_word(0, slot, 5), ((slot + 1) << 20) | 5);
            }
        }
        assert_eq!(state.translate_calls.load(Ordering::Relaxed), 4);

        // Dispatch 2: brand new `ComputeCbufReader` reusing `page_cache` -> 0 new translates!
        page_cache.prepare(&bm, &mm, backing_host);
        {
            let reader = ComputeCbufReader::new_with_cache(
                &bm,
                &mm,
                &[],
                u32::MAX,
                u32::MAX,
                backing_host,
                &mut page_cache,
            );
            for slot in 0..4i32 {
                assert_eq!(reader.read_word(0, slot, 19), ((slot + 1) << 20) | 0x13);
            }
        }
        assert_eq!(
            state.translate_calls.load(Ordering::Relaxed),
            4,
            "persistent ComputeCbufReader cache must avoid repeat translate_to_backing_pa across dispatches"
        );

        // Rebind CB slot 2 -> bumps `compute_uniform_slot_generation(2)`:
        // ONLY slot 2 re-translates (1 call); slots 0, 1, 3 stay cached!
        bm.set_compute_uniform_buffer(
            &mut bc,
            &mm,
            2,
            5 * COMPUTE_CBUF_PAGE_SIZE,
            COMPUTE_CBUF_PAGE_SIZE,
        );
        page_cache.prepare(&bm, &mm, backing_host);
        {
            let reader = ComputeCbufReader::new_with_cache(
                &bm,
                &mm,
                &[],
                u32::MAX,
                u32::MAX,
                backing_host,
                &mut page_cache,
            );
            assert_eq!(reader.read_word(0, 0, 3), (1 << 20) | 3);
            assert_eq!(reader.read_word(0, 1, 3), (2 << 20) | 3);
            assert_eq!(reader.read_word(0, 2, 3), (5 << 20) | 3);
            assert_eq!(reader.read_word(0, 3, 3), (4 << 20) | 3);
        }
        assert_eq!(
            state.translate_calls.load(Ordering::Relaxed),
            5,
            "rebinding slot 2 must invalidate only slot 2"
        );

        // Remapping CPU page 1 -> backing frame 7 and bumping `cpu_remap_gen`
        // must invalidate the persistent cache and observe frame 7 immediately.
        state.page_map.write().insert(1, 7);
        state.cpu_remap_gen.store(2, Ordering::Release);
        page_cache.prepare(&bm, &mm, backing_host);
        {
            let reader = ComputeCbufReader::new_with_cache(
                &bm,
                &mm,
                &[],
                u32::MAX,
                u32::MAX,
                backing_host,
                &mut page_cache,
            );
            assert_eq!(reader.read_word(0, 0, 9), (8 << 20) | 9);
        }
        assert_eq!(state.translate_calls.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn sb_snap_keyed_set_ping_pong_retains_both_variants_with_two_ways() {
        const { assert!(SB_SNAP_WAYS == 2) };

        let prog_ptr = 0x0000_7FF0_1234_5600usize;
        let mut descs_a = [[0u8; 16]; TOTAL_CP_STORAGE_BUFFERS];
        let mut descs_b = [[0u8; 16]; TOTAL_CP_STORAGE_BUFFERS];
        descs_a[0] = [
            0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0, 0, 0, 0,
        ];
        descs_a[1] = [
            0x00, 0x20, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0, 0, 0, 0,
        ];
        descs_b[0] = descs_a[1];
        descs_b[1] = descs_a[0];

        let hash_a = sb_snap_quick_desc_hash(0b11, 2, &descs_a);
        let hash_b = sb_snap_quick_desc_hash(0b11, 2, &descs_b);
        assert_ne!(hash_a, 0);
        assert_ne!(hash_b, 0);
        assert_ne!(hash_a, hash_b);

        let mut table: Vec<[SbSnapWay; SB_SNAP_WAYS]> = (0..SB_SNAP_SETS)
            .map(|_| std::array::from_fn(|_| SbSnapWay::empty()))
            .collect();
        let set_a = sb_snap_keyed_set_idx(prog_ptr, hash_a);
        let set_b = sb_snap_keyed_set_idx(prog_ptr, hash_b);
        let stamp = SbSnapStamp {
            remap_gen: 1,
            desc_count: 2,
        };

        // Insert variant A then variant B (whether they land in distinct sets or
        // collide in the same 2-way set, both must survive ping-pong `A -> B -> A -> B`).
        promote_sb_snap_way(&mut table[set_a], SB_SNAP_WAYS - 1);
        table[set_a][0].stamp = stamp;
        table[set_a][0].desc_hash = hash_a;
        table[set_a][0].valid_mask = 0b11;
        table[set_a][0].descs[..2].copy_from_slice(&descs_a[..2]);

        promote_sb_snap_way(&mut table[set_b], SB_SNAP_WAYS - 1);
        table[set_b][0].stamp = stamp;
        table[set_b][0].desc_hash = hash_b;
        table[set_b][0].valid_mask = 0b11;
        table[set_b][0].descs[..2].copy_from_slice(&descs_b[..2]);

        for _ in 0..4 {
            let hit_a = table[set_a]
                .iter()
                .position(|w| {
                    w.stamp == stamp && w.desc_hash == hash_a && w.descs[..2] == descs_a[..2]
                })
                .expect("variant A must remain resident on ping-pong");
            promote_sb_snap_way(&mut table[set_a], hit_a);

            let hit_b = table[set_b]
                .iter()
                .position(|w| {
                    w.stamp == stamp && w.desc_hash == hash_b && w.descs[..2] == descs_b[..2]
                })
                .expect("variant B must remain resident on ping-pong");
            promote_sb_snap_way(&mut table[set_b], hit_b);
        }
    }

    #[test]
    fn collect_bindings_cb_slot_mask_excludes_arrays_and_sampler_only() {
        use crate::image::{FormatInfo, TextureBindingInfo};
        use ryujinx_graphics_gal::Target;
        use ryujinx_graphics_shader::enums::TextureUsageFlags;

        // Single texture on CB 1, bindless array on CB 3, sampler-only on CB 5.
        let bindings = [
            TextureBindingInfo::new(
                Target::Texture2D,
                FormatInfo::INVALID,
                0,
                0,
                1,
                1,
                4,
                TextureUsageFlags::empty(),
            ),
            TextureBindingInfo::new(
                Target::Texture2D,
                FormatInfo::INVALID,
                0,
                1,
                16,
                3,
                8,
                TextureUsageFlags::empty(),
            ),
            TextureBindingInfo::new_sampler_only(
                Target::Texture2D,
                0,
                2,
                1,
                5,
                12,
                TextureUsageFlags::empty(),
            ),
        ];
        assert_eq!(
            collect_bindings_cb_slot_mask(&bindings, None, 0),
            1u32 << 1,
            "single-slot CB mask must exclude array_length > 1 and is_sampler_only"
        );
        assert_eq!(
            collect_bindings_cb_slot_mask_filtered(&bindings, None, 0, false),
            (1u32 << 3) | (1u32 << 5),
            "extra CB mask must retain array and sampler-only slots for QMDv3 lazy CB binding"
        );
    }

    #[test]
    fn sb_snap_slot_cached_resolution_bypasses_slow_path_for_contig_and_multi() {
        use crate::image::sampler_pool_cache::SamplerPoolCache;
        use crate::image::texture_cache::TextureCache;
        use crate::image::texture_manager::TextureManager;
        use crate::image::texture_pool_cache::TexturePoolCache;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;
        use crate::memory::{BufferCache, BufferManager};
        use crate::shader::ShaderCache;

        const { assert!(SB_SNAP_WAYS == 2) };

        let ctx = Arc::new(GpuContext::new(
            RecordingRenderer::new(),
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let (buffer_renderer, phys, buffer_ctx) = make_test_deps(0x4_0000);
        let mm = Arc::new(MemoryManager::new(Box::new(Arc::clone(&phys))));
        // Contiguous SSBO at VA 0x1_0000 -> PA 0x4000 (4 KiB).
        mm.map(0x4000, 0x1_0000, 0x1000, PteKind::Pitch);
        // Non-contiguous 2-page SSBO at VA 0x2_0000 -> PA 0x8000 + PA 0xC000.
        mm.map(0x8000, 0x2_0000, 0x1000, PteKind::Pitch);
        mm.map(0xC000, 0x2_1000, 0x1000, PteKind::Pitch);

        let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));
        channel.bind_memory(Arc::clone(&mm));
        let mut engine = ComputeClass::new(Arc::clone(&ctx), channel);

        let mut bm = BufferManager::new();
        let mut bc = BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx);
        let mut tm = TextureManager::new();
        let mut tc = TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys));
        let mut tpc = TexturePoolCache::new(Arc::clone(&ctx));
        let mut spc = SamplerPoolCache::new(Arc::clone(&ctx));
        let mut sc = ShaderCache::new(Arc::clone(&ctx), Arc::new(RecordingRenderer::new()));
        let mut sbu = SupportBufferUpdater::new();
        let guest_writes = GuestWriteJournal::default();
        let mut deps = StateUpdaterDeps {
            context: &ctx,
            memory_manager: &mm,
            physical_memory: &phys,
            buffer_manager: &mut bm,
            buffer_cache: &mut bc,
            texture_manager: &mut tm,
            texture_cache: &mut tc,
            texture_pool_cache: &mut tpc,
            sampler_pool_cache: &mut spc,
            shader_cache: &mut sc,
            support_buffer_updater: &mut sbu,
            guest_writes: &guest_writes,
        };
        let caps = ryujinx_graphics_gal::Capabilities {
            storage_buffer_offset_alignment: 16,
            ..ctx.capabilities().clone()
        };
        let align = caps.storage_buffer_offset_alignment as u64;
        let remap_gen = mm.remap_generation();
        let frame = deps.buffer_cache.frame_number();
        engine.cp_ssbo_cache_buf_gen = deps.buffer_cache.removal_generation();

        // 1) Cold contiguous bind populates `resolved_pa` / `resolved_cache_gen`.
        let mut contig = SbSnapSlot {
            sb_va: 0x1_0000,
            chosen_size: 0x1000,
            explicit_raw_sz: 0x1000,
            ..SbSnapSlot::EMPTY
        };
        assert!(engine.bind_resolved_compute_sb_slot(
            &mut deps,
            &caps,
            0,
            &mut contig,
            BufferUsageFlags::WRITE,
            align,
            remap_gen,
            frame,
        ));
        assert_eq!(contig.resolved_pa, 0x4000);
        assert_eq!(contig.resolved_aligned_size, 0x1000);
        assert_eq!(contig.resolved_cache_gen, engine.cp_ssbo_cache_buf_gen);
        assert!(contig.resolved_multi.is_none());

        // 2) Cold non-contiguous bind populates `resolved_multi`.
        let mut multi = SbSnapSlot {
            sb_va: 0x2_0000,
            chosen_size: 0x2000,
            explicit_raw_sz: 0x2000,
            ..SbSnapSlot::EMPTY
        };
        assert!(engine.bind_resolved_compute_sb_slot(
            &mut deps,
            &caps,
            0,
            &mut multi,
            BufferUsageFlags::empty(),
            align,
            remap_gen,
            frame,
        ));
        assert_eq!(multi.resolved_pa, PTE_UNMAPPED);
        assert_eq!(multi.resolved_cache_gen, engine.cp_ssbo_cache_buf_gen);
        assert_eq!(
            multi.resolved_multi.as_ref().expect("multi cached").count(),
            2
        );

        // 3) Ping-pong rebind of BOTH contiguous and multi hits cached resolution
        //    with zero slow binds (`updated == false`, `sb_slow_16b` unchanged).
        assert_eq!(contig.resolved_cache_gen, engine.cp_ssbo_cache_buf_gen);
        let slow_before = engine.diag.sb_slow_16b;
        let pool_hits_before = engine.diag.sb_pool_hits;
        assert!(!engine.bind_resolved_compute_sb_slot(
            &mut deps,
            &caps,
            0,
            &mut contig,
            BufferUsageFlags::WRITE,
            align,
            remap_gen,
            frame,
        ));
        assert!(!engine.bind_resolved_compute_sb_slot(
            &mut deps,
            &caps,
            0,
            &mut multi,
            BufferUsageFlags::empty(),
            align,
            remap_gen,
            frame,
        ));
        assert_eq!(engine.diag.sb_slow_16b, slow_before);
        assert_eq!(engine.diag.sb_pool_hits, pool_hits_before + 2);
    }

    #[test]
    fn bda_sync_key_ignores_divergence_gen_only_when_all_buffers_overlaid() {
        let base = BdaSyncKey {
            cache_id: 1,
            remap_gen: 10,
            backing_gen: 3,
            eviction_gen: 4,
            delta_cursor: 50,
            tex_gen_bucket: 2,
            frame_bucket: 1,
            divergence_gen: 7,
            bda_evict_gen: 0,
            hole_slab_dirty_gen: 0,
        };
        let mut div_bumped = base;
        div_bumped.divergence_gen = 8;

        assert!(!base.matches(div_bumped, false));
        assert!(base.matches(div_bumped, true));

        // `delta_cursor`, `backing_gen`, and `remap_gen` still invalidate even
        // when `all_buffers_overlaid` is true.
        let mut remap_bumped = div_bumped;
        remap_bumped.remap_gen = 11;
        assert!(!base.matches(remap_bumped, true));

        let mut delta_bumped = div_bumped;
        delta_bumped.delta_cursor = 51;
        assert!(!base.matches(delta_bumped, true));

        let mut backing_bumped = div_bumped;
        backing_bumped.backing_gen = 4;
        assert!(!base.matches(backing_bumped, true));
    }

    #[test]
    fn compute_readback_gating_requires_readback_ssbo_bda_write_or_linear_image() {
        assert!(!should_mark_pending_readback_dispatch(false, false, false));
        assert!(should_mark_pending_readback_dispatch(true, false, false));
        assert!(should_mark_pending_readback_dispatch(false, true, false));
        assert!(should_mark_pending_readback_dispatch(false, false, true));
    }

    #[test]
    fn qmd_v3_readback_sync_skips_raw_dispatches_and_buffer_semaphores_and_rate_limits_cpu_releases()
     {
        use super::super::compute_qmd::QmdV3Release;
        use crate::image::sampler_pool_cache::SamplerPoolCache;
        use crate::image::texture_cache::TextureCache;
        use crate::image::texture_manager::TextureManager;
        use crate::image::texture_pool_cache::TexturePoolCache;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::support_buffer_updater::SupportBufferUpdater;
        use crate::memory::{BufferCache, BufferManager, BufferStage};
        use crate::shader::ShaderCache;
        use crate::synchronization::SyncActionHandler;

        struct NoopSyncAction;
        impl SyncActionHandler for NoopSyncAction {
            fn sync_action(&mut self, _syncpoint: bool) -> bool {
                true
            }
        }

        const QMD_VA: u64 = 0x2000;
        const CPU_SEM_VA: u64 = 0x3000;
        const BUF_SEM_VA: u64 = 0x4000;
        const UNMAPPED_SEM_VA: u64 = 0x9000;

        let ctx = Arc::new(GpuContext::new(
            RecordingRenderer::new(),
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let (buffer_renderer, phys, buffer_ctx) = make_test_deps(0x10000);
        let mm = Arc::new(MemoryManager::new(Box::new(Arc::clone(&phys))));
        mm.map(0x4000, QMD_VA, 0x1000, PteKind::Pitch);
        mm.map(0x6000, CPU_SEM_VA, 0x1000, PteKind::Pitch);
        mm.map(0x8000, BUF_SEM_VA, 0x1000, PteKind::Pitch);

        let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));
        channel.bind_memory(Arc::clone(&mm));
        let mut engine = ComputeClass::new(Arc::clone(&ctx), channel);
        engine.write(
            off(core::mem::offset_of!(ComputeClassState, send_pcas_a)),
            (QMD_VA >> 8) as i32,
        );

        let mut bc = BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx);
        // Back `BUF_SEM_VA` (PA 0x8000) with a GPU buffer so `overlaps_buf == true`.
        bc.create_buffer(0x8000, 0x1000, BufferStage::Compute);

        let guest_writes = GuestWriteJournal::default();
        let mut deps = StateUpdaterDeps {
            context: &ctx,
            memory_manager: &mm,
            physical_memory: &phys,
            buffer_manager: &mut BufferManager::new(),
            buffer_cache: &mut bc,
            texture_manager: &mut TextureManager::new(),
            texture_cache: &mut TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys)),
            texture_pool_cache: &mut TexturePoolCache::new(Arc::clone(&ctx)),
            sampler_pool_cache: &mut SamplerPoolCache::new(Arc::clone(&ctx)),
            shader_cache: &mut ShaderCache::new(
                Arc::clone(&ctx),
                Arc::new(RecordingRenderer::new()),
            ),
            support_buffer_updater: &mut SupportBufferUpdater::new(),
            guest_writes: &guest_writes,
        };

        let arm_readback = || {
            ctx.register_sync_action(Box::new(NoopSyncAction), false);
            ctx.set_pending_readback_sync();
        };
        let make_rel = |address: u64, payload_lo: u32| QmdV3Release {
            address,
            payload_lo,
            payload_hi: 0,
            reduction_op: 0,
            reduction_format: 0,
            reduction_enable: false,
            payload64: false,
            structure_size: 1,
        };

        // 1) Raw `QMDv3` dispatch without semaphore releases must NOT fire host sync.
        let mut words = [0; 64];
        words[18] = 3 << 4;
        phys.write_untracked(0x4000, &ComputeQmd::from_words(words).to_le_bytes());
        arm_readback();
        let sync0 = ctx.sync_number();
        engine.dispatch_pcas2(2, &mut deps);
        assert_eq!(ctx.sync_number(), sync0);
        assert!(ctx.has_pending_readback_sync());

        // 2) `QMDv3` semaphore release overlapping a GPU buffer (`overlaps_buf == true`)
        //    must NOT fire host sync, and caches `tex_struct_gen` + `overlaps_tex == false`
        //    inside `CachedPageOverlap` so repeat hits skip `TextureCache::has_overlap_range`.
        engine.release_qmd_v3_semaphore_cached(&deps, make_rel(BUF_SEM_VA, 1));
        assert_eq!(ctx.sync_number(), sync0);
        assert!(ctx.has_pending_readback_sync());
        let buf_slot = ((BUF_SEM_VA >> 12) & (CACHED_PAGE_SLOTS as u64 - 1)) as usize;
        assert_eq!(
            engine.last_rel_pages[buf_slot].tex_struct_gen,
            deps.texture_cache.generation_for_64m_bucket(0x8000)
        );
        assert!(!engine.last_rel_pages[buf_slot].overlaps_tex);

        // 3) Unmapped `QMDv3` semaphore release (`page_pa == PTE_UNMAPPED`) must NOT fire host sync.
        engine.release_qmd_v3_semaphore_cached(&deps, make_rel(UNMAPPED_SEM_VA, 2));
        assert_eq!(ctx.sync_number(), sync0);
        assert!(ctx.has_pending_readback_sync());

        // 3b) CPU-visible `QMDv3` semaphore release on a channel with NO pending
        //     readback dispatches MUST NOT fire a global readback host sync for
        //     other channels.
        assert!(!engine.has_pending_writable_dispatch);
        engine.release_qmd_v3_semaphore_cached(&deps, make_rel(CPU_SEM_VA, 2));
        assert_eq!(ctx.sync_number(), sync0);
        assert!(ctx.has_pending_readback_sync());

        // Advance past early frame numbers used by other concurrent unit tests
        // so `LAST_GUEST_READBACK_STALL_FRAME` from sibling tests cannot mark
        // this frame urgent.
        for _ in 0..1000 {
            let _ = ctx.advance_frame();
        }

        // 4) Once this channel has executed a readback-relevant dispatch, the first
        //    CPU-visible `QMDv3` semaphore release (`!overlaps_buf`) fires host
        //    sync, stores the POST-sync `sync_number()`, and clears
        //    `has_pending_writable_dispatch`.
        engine.has_pending_writable_dispatch = true;
        engine.release_qmd_v3_semaphore_cached(&deps, make_rel(CPU_SEM_VA, 3));
        assert_eq!(ctx.sync_number(), sync0 + 1);
        assert_eq!(
            engine.last_rel_readback_sync,
            sync0 + 1,
            "last_rel_readback_sync must store post-sync context.sync_number()"
        );
        assert!(!engine.has_pending_writable_dispatch);
        assert!(!ctx.has_pending_readback_sync());

        // 5a) Non-urgent rapid back-to-back CPU-visible releases in the same frame
        //     coalesce for 128 suppressed releases, then fire on the 129th release.
        arm_readback();
        engine.has_pending_writable_dispatch = true;
        for i in 0..128u32 {
            engine.release_qmd_v3_semaphore_cached(&deps, make_rel(CPU_SEM_VA, 10 + i));
            assert_eq!(
                ctx.sync_number(),
                sync0 + 1,
                "non-urgent release #{i} must be coalesced inside 128-release window"
            );
            assert!(ctx.has_pending_readback_sync());
            assert!(engine.has_pending_writable_dispatch);
        }
        engine.release_qmd_v3_semaphore_cached(&deps, make_rel(CPU_SEM_VA, 138));
        assert_eq!(ctx.sync_number(), sync0 + 2);
        assert_eq!(engine.last_rel_readback_sync, sync0 + 2);
        assert!(!engine.has_pending_writable_dispatch);
        assert!(!ctx.has_pending_readback_sync());

        // 5b) Urgent (recent compute readback stall) releases tighten to
        //     `200 us / 8` suppressed releases, coalescing 8 rapid releases
        //     and firing on the 9th release even when `overlaps_buf == true`.
        crate::memory::buffer::set_compute_readback_stall_frame_for_test(ctx.frame_number());
        arm_readback();
        engine.has_pending_writable_dispatch = true;
        for i in 0..8u32 {
            // Refresh the timestamp inside the loop so transient OS scheduler
            // preemption cannot trigger the 200 us timer during the count check.
            engine.last_rel_readback_instant = Some(std::time::Instant::now());
            engine.release_qmd_v3_semaphore_cached(&deps, make_rel(BUF_SEM_VA, 200 + i));
            assert_eq!(
                ctx.sync_number(),
                sync0 + 2,
                "urgent release #{i} must be coalesced inside 8-release window"
            );
            assert!(ctx.has_pending_readback_sync());
            assert!(engine.has_pending_writable_dispatch);
        }
        engine.last_rel_readback_instant = Some(std::time::Instant::now());
        engine.release_qmd_v3_semaphore_cached(&deps, make_rel(BUF_SEM_VA, 208));
        assert_eq!(ctx.sync_number(), sync0 + 3);
        assert_eq!(engine.last_rel_readback_sync, sync0 + 3);
        assert!(!engine.has_pending_writable_dispatch);
        assert!(!ctx.has_pending_readback_sync());

        // 6) A frame change immediately bypasses the cooldown window.
        arm_readback();
        engine.has_pending_writable_dispatch = true;
        let _ = ctx.advance_frame();
        engine.release_qmd_v3_semaphore_cached(&deps, make_rel(CPU_SEM_VA, 205));
        assert_eq!(ctx.sync_number(), sync0 + 4);
        assert_eq!(engine.last_rel_readback_sync, sync0 + 4);
        assert!(!engine.has_pending_writable_dispatch);
        assert!(!ctx.has_pending_readback_sync());
        crate::memory::buffer::set_compute_readback_stall_frame_for_test(u64::MAX);
    }

    #[test]
    fn compute_image_track_mode_gates_non_hmma_off_and_arena_mru_caches_top_span() {
        let context = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));
        let mut engine = ComputeClass::new(context, channel);
        assert_eq!(
            engine.compute_image_track_mode(false, true),
            ComputeImageTrackMode::None
        );
        assert_eq!(
            engine.compute_image_track_mode(false, false),
            ComputeImageTrackMode::None
        );
        assert_eq!(
            engine.compute_image_track_mode(true, true),
            ComputeImageTrackMode::All
        );
        engine.has_seen_hmma_shader = true;
        assert_eq!(
            engine.compute_image_track_mode(false, true),
            ComputeImageTrackMode::ColorInputsOnly
        );
        assert_eq!(
            engine.compute_image_track_mode(false, false),
            ComputeImageTrackMode::None
        );

        // Verify `PersistentComputeCbufPageCache` initializes `arena_mru` empty,
        // preserves it across matching `prepare_with_remap_gen`, and clears it
        // on generation change.
        let bm = crate::memory::buffer_manager::BufferManager::new();
        let mut cache = PersistentComputeCbufPageCache::new();
        assert_eq!(cache.arena_mru.host_base, 0);
        cache.prepare_with_remap_gen(&bm, 1, 7, Some((0x4000, 0x10_0000)));
        cache.arena_mru = ComputeArenaMru {
            va_base: 0x10_0000,
            va_end: 0x20_0000,
            host_base: 0x4000,
            remap_gen: 7,
        };
        cache.prepare_with_remap_gen(&bm, 1, 7, Some((0x4000, 0x10_0000)));
        assert_eq!(cache.arena_mru.host_base, 0x4000);
        cache.prepare_with_remap_gen(&bm, 1, 8, Some((0x4000, 0x10_0000)));
        assert_eq!(cache.arena_mru.host_base, 0);
    }
}
