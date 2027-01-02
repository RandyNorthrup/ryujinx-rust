// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Texture cache: the central registry that finds or creates textures for a
//! given guest memory range and resolves overlaps/views between them.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.TextureCache`. This module
//! currently provides the self-contained classification logic -- deciding
//! whether a texture is a good candidate for resolution upscaling
//! (`is_upscale_compatible`/`upscale_safe_mode`) and the render/copy width
//! heuristic (`get_minimum_width_in_gob`). The `FindOrCreateTexture` family
//! (the `MultiRangeList<Texture>` storage, overlap detection, and host-texture
//! creation through the renderer) is layered on next.

// The cache struct + FindOrCreateTexture arrive next; until then only the
// classification logic below is exercised (by tests).
#![allow(dead_code)]

use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use ryujinx_common::utilities::bit_utils::{align_down_i32, align_up_i32, div_round_up_i32};
use ryujinx_graphics_gal::{Format, Renderer, Target, TextureHostCaps};
use ryujinx_graphics_texture::size_calculator::get_mip_gob_block_sizes;
use ryujinx_memory::range::{
    AddressRange, MemoryRange, MultiRange, MultiRangeItem, MultiRangeList,
};

use crate::constants::{GOB_ALIGNMENT, STRIDE_ALIGNMENT};
use crate::engine::twod::TwodTexture;
use crate::gpu_context::GpuContext;
use crate::image::auto_delete_cache::{
    AutoDeleteCache, EvictionPolicy, IdleLimits, VERY_LOW_VRAM_BYTES, select_coldest,
    select_coldest_with_policy,
};
use crate::image::eviction_history::EvictionHistory;
use crate::image::host_data_cache;
use crate::image::texture::{AddressRanges, Texture};
use crate::image::texture_compatibility::{can_recompress_astc_to_bc7, can_texture_flush};
use crate::image::texture_group::TextureGroup;
use crate::image::{
    FormatInfo, TextureInfo, TextureMatchQuality, TextureScaleMode, TextureSearchFlags,
};
use crate::memory::PhysicalMemory;

/// How sampler lookups that missed the O(1) path were resolved, plus textures
/// (including render targets) evicted because of VRAM pressure or the sampler
/// budget (`RYUJINX_DIAG_STATS=1`).
static SAMPLER_RESOLVE_MATCH: AtomicU64 = AtomicU64::new(0);
static SAMPLER_RESOLVE_VIEW: AtomicU64 = AtomicU64::new(0);
static SAMPLER_RESOLVE_COPY: AtomicU64 = AtomicU64::new(0);
static SAMPLER_RESOLVE_NEW: AtomicU64 = AtomicU64::new(0);
/// Evictions and evicted bytes by [`EvictionCause`].
static EVICTIONS: [(AtomicU64, AtomicU64); 5] =
    [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 5];
/// Layer-2 in-place system-RAM demotions `(count, freed_vram_bytes)`.
static DEMOTED_SYSRAM: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));
/// In-place `1x1x1` placeholder evictions `(count, freed_vram_bytes)` (`0` extra RAM).
static EVICTED_PLACEHOLDER: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));
/// Latched `true` once any texture has been evicted, placeholder-stubbed, or
/// demoted in the current session so whole ASTC decodes do not crowd out
/// streaming sparse tiles in `host_data_cache` while `evictions == 0`.
static ANY_TEXTURE_EVICTION: AtomicBool = AtomicBool::new(false);

/// Returns `true` once any texture eviction or demotion has occurred in the
/// current session.
#[inline]
pub(crate) fn has_any_texture_eviction() -> bool {
    ANY_TEXTURE_EVICTION.load(AtomicOrdering::Acquire)
}

/// Textures that were loaded again soon after they were evicted.
static RELOADS: AtomicU64 = AtomicU64::new(0);

/// Returns and resets `(count, freed_vram_bytes)` for Layer-2 in-place
/// system-RAM demotions (`[diag-tp-why]` / `[diag-tex]`).
pub(crate) fn take_demoted_sysram_stats() -> (u64, u64) {
    (
        DEMOTED_SYSRAM.0.swap(0, AtomicOrdering::Relaxed),
        DEMOTED_SYSRAM.1.swap(0, AtomicOrdering::Relaxed),
    )
}

/// Returns and resets `(count, freed_vram_bytes)` for in-place `1x1x1`
/// placeholder evictions (`[diag-tex]`).
pub(crate) fn take_evicted_placeholder_stats() -> (u64, u64) {
    (
        EVICTED_PLACEHOLDER.0.swap(0, AtomicOrdering::Relaxed),
        EVICTED_PLACEHOLDER.1.swap(0, AtomicOrdering::Relaxed),
    )
}

/// Returns and resets the number of textures that were evicted by mistake, judging by
/// how soon they were loaded again.
pub(crate) fn take_eviction_reloads() -> u64 {
    RELOADS.swap(0, AtomicOrdering::Relaxed)
}

/// Why a texture is evicted, for `RYUJINX_DIAG_STATS=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvictionCause {
    /// VRAM usage is close to its budget.
    Headroom,
    /// VRAM is nearly full.
    Severe,
    /// More textures ended up in system RAM.
    Spill,
    /// Sampled textures exceed their budget.
    SamplerBudget,
    /// Textures are still in system RAM, and this one was unused for very long.
    Reclaim,
}

/// Steps of making room in VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvictionStep {
    /// Looking for the coldest textures.
    Scan,
    /// Evicting a texture whose contents have to be read back first.
    ReadBack,
    /// Evicting any other texture.
    Drop,
}

/// Bytes evicted by [`EvictionStep::ReadBack`].
static READ_BACK_BYTES: AtomicU64 = AtomicU64::new(0);

/// How often each [`EvictionStep`] happened, and the nanoseconds it took.
static EVICTION_STEPS: [(AtomicU64, AtomicU64); 3] =
    [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 3];

impl EvictionStep {
    fn finish(self, start: Instant) {
        let (count, total_ns) = &EVICTION_STEPS[self as usize];
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(0);
        count.fetch_add(1, AtomicOrdering::Relaxed);
        total_ns.fetch_add(ns, AtomicOrdering::Relaxed);
    }
}

/// Returns and resets the `(count, nanoseconds)` of each [`EvictionStep`].
pub(crate) fn take_eviction_times() -> [(u64, u64); 3] {
    [0, 1, 2].map(|step| {
        let (count, ns): &(AtomicU64, AtomicU64) = &EVICTION_STEPS[step];
        (
            count.swap(0, AtomicOrdering::Relaxed),
            ns.swap(0, AtomicOrdering::Relaxed),
        )
    })
}

/// Returns and resets the evicted bytes that had to be read back.
pub(crate) fn take_read_back_bytes() -> u64 {
    READ_BACK_BYTES.swap(0, AtomicOrdering::Relaxed)
}

/// Returns and resets the `(count, bytes)` evicted by [`EvictionCause`].
pub(crate) fn take_eviction_stats() -> [(u64, u64); 5] {
    [0, 1, 2, 3, 4].map(|cause| {
        let (count, bytes): &(AtomicU64, AtomicU64) = &EVICTIONS[cause];
        (
            count.swap(0, AtomicOrdering::Relaxed),
            bytes.swap(0, AtomicOrdering::Relaxed),
        )
    })
}

/// Returns and resets `[match, view, copy, new]` sampler counters.
pub(crate) fn take_sampler_resolve_stats() -> [u64; 4] {
    [
        &SAMPLER_RESOLVE_MATCH,
        &SAMPLER_RESOLVE_VIEW,
        &SAMPLER_RESOLVE_COPY,
        &SAMPLER_RESOLVE_NEW,
    ]
    .map(|counter| counter.swap(0, AtomicOrdering::Relaxed))
}

#[inline]
fn count_sampler_resolve(is_sampler: bool, counter: &AtomicU64) {
    if is_sampler {
        counter.fetch_add(1, AtomicOrdering::Relaxed);
    }
}

/// How long an eviction is assumed not to show up in the reported VRAM usage yet:
/// pools have to drop their references, the GPU has to finish with the memory, and
/// the backend only queries the usage a few times per second.
const TRIM_SETTLE_TIME: Duration = Duration::from_millis(1500);
/// Shorter settle window used while VRAM is spilling or under severe pressure so
/// small-VRAM GPUs react within frames during heavy scene loads.
const TRIM_SETTLE_TIME_SEVERE: Duration = Duration::from_millis(500);
/// Evicted memory that the reported VRAM usage may still include.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrimInFlight {
    /// Start of the current [`TRIM_SETTLE_TIME`].
    start: Instant,
    bytes: u64,
    /// The last reported usage, which included all of `bytes`.
    used_mib: u64,
}

/// Lightweight 1-frame settle state for proactive frame-boundary demotion
/// (avoids `TRIM_SETTLE_TIME = 1500 ms` stalling proactive drain while still
/// preventing double-demotion before deferred image frees retire on the next
/// presented frame).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProactiveDemoteInFlight {
    frame: u64,
    bytes: u64,
    used_mib: u64,
}

/// What [`TextureCache::proactive_frame_boundary_demote`] found when it last reclaimed all
/// that it could, and that was not enough.
#[derive(Clone, Copy)]
struct ExhaustedDemote {
    frame: u64,
    used_mib: u64,
    /// [`TextureCache::rt_cache_gen`] at that time.
    index_gen: u64,
    /// Whether it used the shorter idle times for when VRAM spills.
    tight: bool,
    /// Whether it left everything alone that cannot move to system memory.
    demote_only: bool,
}

impl ExhaustedDemote {
    /// Whether `now` would not find anything that this one did not.
    const fn covers(&self, now: &Self) -> bool {
        now.frame.saturating_sub(self.frame) < TRIM_RETRY_FRAMES
            && now.used_mib.abs_diff(self.used_mib) < DEMOTE_RETRY_USAGE_MIB
            && now.index_gen == self.index_gen
            && (self.tight || !now.tight)
            && (!self.demote_only || now.demote_only)
    }
}

/// How much of what was evicted from direct bindless arrays may come back per frame.
const DIRECT_RESTORE_MAX_BYTES_PER_FRAME: u64 = 32 * 1024 * 1024;

/// What [`TextureCache::take_direct_restore_budget`] granted in `frame`.
#[derive(Default)]
struct DirectRestores {
    frame: u64,
    bytes: u64,
}

/// Tells textures that spilled recently from those that did a while ago.
///
/// They stay in system RAM for as long as they live, even if VRAM has enough headroom
/// again. From then on, they are no reason to evict others earlier.
#[derive(Default)]
struct SpillHistory {
    last_bytes: u64,
    /// When it last grew, or there was too little headroom.
    pressure_frame: u64,
    settled_bytes: u64,
}

impl SpillHistory {
    /// Returns how many of the `spilled` bytes were added since there was headroom for at
    /// least [`SPILL_SETTLE_FRAMES`] without any growth.
    fn recent_bytes(&mut self, spilled: u64, cur_frame: u64, has_headroom: bool) -> u64 {
        if spilled > self.last_bytes || !has_headroom {
            self.pressure_frame = cur_frame;
        }
        self.last_bytes = spilled;
        if cur_frame.saturating_sub(self.pressure_frame) >= SPILL_SETTLE_FRAMES {
            self.settled_bytes = spilled;
        }
        self.settled_bytes = self.settled_bytes.min(spilled);
        spilled - self.settled_bytes
    }
}

/// Frames of headroom after which what spilled before no longer counts as pressure.
const SPILL_SETTLE_FRAMES: u64 = 60;
/// Change of the VRAM usage that is worth another look for cold textures right away.
const DEMOTE_RETRY_USAGE_MIB: u64 = 16;
/// Frames to wait after finding too few cold textures before looking again.
const TRIM_RETRY_FRAMES: u64 = 15;
/// Frames to wait before retrying eviction after exhaustion under severe pressure
/// or live spill (longer backoff prevents reload-eviction storms once the working
/// set is already down to live textures).
const TRIM_RETRY_FRAMES_SEVERE: u64 = 24;
/// Largest VRAM budget for which less headroom is kept free, as on a small card most
/// of it is needed by the working set.
const SMALL_HEADROOM_MAX_BUDGET_MIB: u64 = 4608;
/// Smallest render target for which room is made before creating it.
const MIN_UPCOMING_TARGET_BYTES: u64 = 16 * 1024 * 1024;
/// Largest VRAM budget for which ASTC textures are recompressed without being asked to
/// before VRAM usage approaches saturation.
const AUTO_RECOMPRESS_MAX_BUDGET_MIB: u64 = 5 * 1024;
/// VRAM usage percentage above which large (`> 5 GiB`) GPUs also auto-recompress new ASTC
/// textures to BC7 to prevent Switch 2 ASTC working sets from thrashing into host RAM.
const LARGE_CARD_RECOMPRESS_TRIGGER_PCT: u64 = 80;
/// Live VRAM spill bytes above which large (`> 5 GiB`) GPUs auto-recompress new ASTC textures.
const LARGE_CARD_RECOMPRESS_SPILL_BYTES: u64 = 64 * 1024 * 1024;
/// Single-texture uncompressed RGBA8 footprint above which an ASTC texture is immediately
/// recompressed to BC7 on GPUs up to [`GIANT_ASTC_MAX_BUDGET_MIB`].
const GIANT_ASTC_RGBA8_BYTES: u64 = 64 * 1024 * 1024;
/// Single-texture BC7 footprint above which an `Astc5x5+` texture immediately drops mip 0
/// on GPUs up to [`GIANT_ASTC_MAX_BUDGET_MIB`] (e.g. `1365x1365x90` `224 MiB -> 56 MiB`).
const GIANT_ASTC_BC7_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum VRAM budget for proactive giant-ASTC BC7 recompression and mip-0 drop.
const GIANT_ASTC_MAX_BUDGET_MIB: u64 = 16 * 1024;
/// VRAM usage percentage above which ASTC mip-0 drop activates even on large cards or
/// `Aggressive` VRAM mode to avoid spilling into host RAM / swap.
const MIP_DROP_PRESSURE_TRIGGER_PCT: u64 = 75;
/// Most of the VRAM held by the backend but not in use that counts as headroom. Large
/// textures do not fit into the gaps, however many of them there are.
const MAX_REUSABLE_VRAM_MIB: u64 = 256;
/// Same for budgets up to [`SMALL_HEADROOM_MAX_BUDGET_MIB`]. There is little room between
/// the headroom and severe pressure, and counting more would skip right to the latter.
const SMALL_MAX_REUSABLE_VRAM_MIB: u64 = 128;
/// Percentage of a budget up to [`SMALL_HEADROOM_MAX_BUDGET_MIB`] from which on sampled
/// textures over their own budget are evicted. That is before the headroom is used up, as
/// there would be nothing left for them to do otherwise.
const SMALL_SAMPLER_TRIGGER_PCT: u64 = 75;

/// Minimum VRAM size of a `direct_bindless_pinned` texture eligible for Layer-2
/// in-place system-RAM demotion.
const DEMOTE_MIN_BYTES: u64 = 256 * 1024;
/// Idle frames before a superseded `db=1` texture is stubbed in-place to a
/// `1x1x1` placeholder (`0` VRAM + `0` extra host RAM).
const PLACEHOLDER_SUPERSEDED_IDLE_FRAMES: u64 = 8;
/// Idle frames before a superseded `direct_bindless_pinned` texture is
/// zero-copy demoted in-place to system RAM.
const DEMOTE_SUPERSEDED_IDLE_FRAMES: u64 = 12;
/// Idle frames before a cold non-sampler or depth/float RT `db=1` texture is
/// demoted in-place under proactive/headroom (non-spilling discrete GPU vs
/// spill/low-VRAM), severe, and spill.
const DEMOTE_RT_IDLE_PROACTIVE: u64 = 90;
const DEMOTE_RT_IDLE_PROACTIVE_TIGHT: u64 = 30;
const DEMOTE_RT_IDLE_SEVERE: u64 = 24;
const DEMOTE_RT_IDLE_SPILL: u64 = 16;

/// Whether VRAM spill is significant enough to tighten discrete-GPU demotion
/// thresholds, idle floors, and mid-frame emergency bypasses: either active
/// unpaid `spill_debt` or live spill `>= LARGE_CARD_RECOMPRESS_SPILL_BYTES`
/// (64 MiB). Prevents a tiny stale spilled texture from permanently triggering
/// a mid-frame trim cliff on `>= 10 GiB` cards.
const fn is_significant_spill(spilled_bytes: u64, spill_debt: u64) -> bool {
    spill_debt > 0 || spilled_bytes >= LARGE_CARD_RECOMPRESS_SPILL_BYTES
}

const fn demote_rt_idle_frames(
    cause: EvictionCause,
    budget_mib: u64,
    spilled_bytes: u64,
    spill_debt: u64,
) -> u64 {
    let tight = is_significant_spill(spilled_bytes, spill_debt)
        || (budget_mib > 0 && budget_mib <= SMALL_HEADROOM_MAX_BUDGET_MIB);
    match cause {
        EvictionCause::Headroom | EvictionCause::SamplerBudget => {
            if tight {
                DEMOTE_RT_IDLE_PROACTIVE_TIGHT
            } else {
                DEMOTE_RT_IDLE_PROACTIVE
            }
        }
        EvictionCause::Severe => DEMOTE_RT_IDLE_SEVERE,
        EvictionCause::Spill => DEMOTE_RT_IDLE_SPILL,
        EvictionCause::Reclaim => u64::MAX,
    }
}
/// Idle frames before a cold non-ASTC sampled `db=1` texture is demoted in-place
/// to system RAM under proactive/headroom, severe, and spill.
const DEMOTE_SAMPLED_IDLE_PROACTIVE: u64 = 120;
const DEMOTE_SAMPLED_IDLE_SEVERE: u64 = 60;
const DEMOTE_SAMPLED_IDLE_SPILL: u64 = 30;
/// Idle frames before a cold ASTC sampled `db=1` texture is demoted in-place
/// to system RAM under proactive/headroom, severe, and spill.
const DEMOTE_ASTC_IDLE_PROACTIVE: u64 = 240;
const DEMOTE_ASTC_IDLE_SEVERE: u64 = 120;
const DEMOTE_ASTC_IDLE_SPILL: u64 = 60;
/// Most VRAM of cards on which it may run out with only the textures of the bound direct
/// bindless arrays left.
const SMALL_CARD_MAX_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// For how many frames `texture` was unused.
///
/// Direct bindless arrays count as a use of all their textures, unless `is_emergency`:
/// then only those that were used in other ways as well are kept.
fn idle_frames<R: Renderer>(texture: &Texture<R>, cur_frame: u64, is_emergency: bool) -> u64 {
    cur_frame.saturating_sub(if is_emergency {
        texture.last_used_frame()
    } else {
        texture.last_reachable_frame()
    })
}

/// Whether all of `range` is mapped.
fn is_mapped(range: &MultiRange) -> bool {
    range.count() != 0
        && range
            .ranges()
            .iter()
            .all(|sub| sub.address() != crate::memory::PTE_UNMAPPED && sub.size() != 0)
}

/// Whether shaders could have sampled `texture` lately, if only through a direct bindless
/// array.
fn is_reachable<R: Renderer>(texture: &Texture<R>, cur_frame: u64) -> bool {
    idle_frames(texture, cur_frame, false) < PLACEHOLDER_SUPERSEDED_IDLE_FRAMES
}

/// Minimum idle frames before an unowned superseded scaled texture is downscaled
/// to 1.0x upon system-RAM demotion.
const DEMOTE_DOWNSCALE_MIN_IDLE_FRAMES: u64 = 120;
/// Maximum `db=1` textures demoted in one mid-frame trim pass.
const DEMOTE_MAX_COUNT_PER_TRIM: usize = 64;
/// Maximum `DEVICE_LOCAL` VRAM bytes demoted in one mid-frame trim pass.
const DEMOTE_MAX_BYTES_PER_TRIM: u64 = 256 * 1024 * 1024;
/// Maximum `db=1` textures demoted in one proactive frame-boundary pass.
const PROACTIVE_DEMOTE_MAX_COUNT_PER_FRAME: usize = 128;
/// Maximum `DEVICE_LOCAL` VRAM bytes demoted in one proactive frame-boundary pass.
const PROACTIVE_DEMOTE_MAX_BYTES_PER_FRAME: u64 = 512 * 1024 * 1024;
/// Minimum VRAM budget (MiB) considered a `>= 8 GiB` discrete GPU (catching
/// 8 GiB cards and 11 GiB GTX 1080 Ti's `9,917 MiB` budget while staying
/// strictly above `SMALL_HEADROOM_MAX_BUDGET_MIB = 4608`) where non-spilling
/// proactive and mid-frame demotion triggers shift higher to prevent
/// unnecessary 4K RT churn.
const LARGE_DISCRETE_VRAM_MIN_BUDGET_MIB: u64 = 7_000;
/// Proactive frame-boundary demotion trigger (% of VRAM budget) on `< 10 GiB`
/// discrete GPUs or whenever VRAM is actively spilling.
const PROACTIVE_DEMOTE_TRIGGER_PCT: u64 = 68;
/// Proactive frame-boundary demotion target (% of VRAM budget) on `< 10 GiB`
/// discrete GPUs or whenever VRAM is actively spilling.
const PROACTIVE_DEMOTE_TARGET_PCT: u64 = 62;
/// Proactive frame-boundary demotion trigger (% of VRAM budget) on `>= 8 GiB`
/// discrete GPUs while `spilled == 0`.
const LARGE_PROACTIVE_DEMOTE_TRIGGER_PCT: u64 = 72;
/// Proactive frame-boundary demotion target (% of VRAM budget) on `>= 8 GiB`
/// discrete GPUs while `spilled == 0`.
const LARGE_PROACTIVE_DEMOTE_TARGET_PCT: u64 = 66;
/// Minimum host RAM reserved free for the OS, GPU driver, and desktop when
/// demoting textures into system memory (3.0 GiB or 25% of total RAM).
const SYSRAM_DEMOTE_MIN_FREE_HOST_MIB: u64 = 3_072;
const SYSRAM_DEMOTE_FREE_HOST_PCT: u64 = 25;
/// Hard ceiling on total live system-memory demoted textures by host RAM tier.
const SYSRAM_DEMOTE_CAP_TIGHT_BYTES: u64 = 1_536 * 1024 * 1024;
const SYSRAM_DEMOTE_CAP_MEDIUM_BYTES: u64 = 2_560 * 1024 * 1024;
const SYSRAM_DEMOTE_CAP_LARGE_MAX_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const MEDIUM_HOST_RAM_BYTES: u64 = 20 * 1024 * 1024 * 1024;

/// Whether proactive VRAM -> system-memory demotion is safe for this host.
///
/// Disabled when total host RAM is `<= 14 GiB` (e.g. an 11.6 GiB RAM +
/// 11 GiB VRAM 1080 Ti host) or when GPU VRAM is already `>= 60%` of total
/// host RAM: pinning unswappable DMA system RAM on such hosts risks Linux
/// `zram`/swap livelock while ample VRAM already exists. Keeps 16 GiB RAM +
/// 4 GiB VRAM hosts eligible for Layer-2 `SysRAM` demotion (bounded by
/// `SYSRAM_DEMOTE_CAP_TIGHT_BYTES`).
const fn allow_proactive_sysram_demotion_for(host_ram_bytes: u64, vram_budget_mib: u64) -> bool {
    const PROACTIVE_DEMOTE_MIN_HOST_RAM_BYTES: u64 = 14 * 1024 * 1024 * 1024;
    if host_ram_bytes == 0 {
        return true;
    }
    if host_ram_bytes <= PROACTIVE_DEMOTE_MIN_HOST_RAM_BYTES {
        return false;
    }
    let vram_bytes = vram_budget_mib.saturating_mul(1024 * 1024);
    vram_bytes < host_ram_bytes / 100 * 60
}

/// Maximum additional bytes that may be demoted into host system memory without
/// risking host RAM/swap exhaustion (e.g. an 11.6 GiB RAM / 11 GiB VRAM machine).
///
/// Uses BOTH real OS available physical RAM (`avail_host_ram_bytes`, which
/// accounts for OS/desktop usage, `zram`, and unswappable GPU-driver pinned DMA
/// slabs missing from `VmRSS`) and process RSS + tier caps.
///
/// Returns `u64::MAX` when `host_ram_bytes == 0` (unknown / mock host in tests).
const fn sysram_demotion_headroom_bytes(
    host_ram_bytes: u64,
    avail_host_ram_bytes: u64,
    process_rss_mib: u64,
    live_sysram_bytes: u64,
) -> u64 {
    if host_ram_bytes == 0 {
        return u64::MAX;
    }
    let host_ram_mib = host_ram_bytes / (1024 * 1024);
    let pct_reserve = host_ram_mib * SYSRAM_DEMOTE_FREE_HOST_PCT / 100;
    let reserve_mib = if pct_reserve > SYSRAM_DEMOTE_MIN_FREE_HOST_MIB {
        pct_reserve
    } else {
        SYSRAM_DEMOTE_MIN_FREE_HOST_MIB
    };
    let reserve_bytes = reserve_mib.saturating_mul(1024 * 1024);
    let max_rss_mib = host_ram_mib.saturating_sub(reserve_mib);
    let rss_headroom = max_rss_mib
        .saturating_sub(process_rss_mib)
        .saturating_mul(1024 * 1024);
    let total_cap = if host_ram_bytes <= TIGHT_HOST_RAM_BYTES {
        SYSRAM_DEMOTE_CAP_TIGHT_BYTES
    } else if host_ram_bytes <= MEDIUM_HOST_RAM_BYTES {
        SYSRAM_DEMOTE_CAP_MEDIUM_BYTES
    } else {
        let quarter = host_ram_bytes / 4;
        if quarter < SYSRAM_DEMOTE_CAP_LARGE_MAX_BYTES {
            quarter
        } else {
            SYSRAM_DEMOTE_CAP_LARGE_MAX_BYTES
        }
    };
    let cap_headroom = total_cap.saturating_sub(live_sysram_bytes);
    let mut headroom = if rss_headroom < cap_headroom {
        rss_headroom
    } else {
        cap_headroom
    };
    if avail_host_ram_bytes > 0 {
        // Halve real OS available-RAM headroom to leave margin for
        // `gpu-allocator` suballocator block granularity (up to 256 MiB slabs).
        let avail_headroom = avail_host_ram_bytes.saturating_sub(reserve_bytes) / 2;
        if avail_headroom < headroom {
            headroom = avail_headroom;
        }
    }
    headroom
}
/// Mid-frame `make_room_at` demotion fallback trigger (% of VRAM budget) on
/// `< 10 GiB` GPUs or whenever VRAM is actively spilling.
const MIDFRAME_DEMOTE_TRIGGER_PCT: u64 = 78;
/// Mid-frame emergency demotion fallback target (% of VRAM budget) on
/// `< 10 GiB` GPUs or whenever VRAM is actively spilling.
const MIDFRAME_DEMOTE_TARGET_PCT: u64 = 75;
/// Mid-frame `make_room_at` demotion trigger/target (% of VRAM budget) on
/// `>= 8 GiB` discrete GPUs while `spilled == 0`.
const LARGE_MIDFRAME_DEMOTE_TRIGGER_PCT: u64 = 78;
const LARGE_MIDFRAME_DEMOTE_TARGET_PCT: u64 = 74;
/// Maximum non-emergency mid-frame `make_room_at` (`wanted == 0`) reclaim
/// passes per frame so deferred `VkImage` releases have a frame to appear in
/// `VK_EXT_memory_budget` without rescanning thousands of textures on every lookup.
const MIDFRAME_PH_MAX_PASSES_PER_FRAME: u8 = 2;
/// `track_sampled_texture` demotion fallback trigger (% of VRAM budget) on
/// `< 10 GiB` GPUs or whenever VRAM is actively spilling.
const SAMPLER_DEMOTE_TRIGGER_PCT: u64 = 65;

/// Returns `(trigger_pct, target_pct)` for proactive frame-boundary demotion.
const fn proactive_demote_thresholds_pct(
    budget_mib: u64,
    spilled_bytes: u64,
    spill_debt: u64,
) -> (u64, u64) {
    if !is_significant_spill(spilled_bytes, spill_debt)
        && budget_mib >= LARGE_DISCRETE_VRAM_MIN_BUDGET_MIB
    {
        (
            LARGE_PROACTIVE_DEMOTE_TRIGGER_PCT,
            LARGE_PROACTIVE_DEMOTE_TARGET_PCT,
        )
    } else {
        (PROACTIVE_DEMOTE_TRIGGER_PCT, PROACTIVE_DEMOTE_TARGET_PCT)
    }
}

/// Returns `(trigger_pct, target_pct)` for mid-frame `make_room_at` demotion.
const fn midframe_demote_thresholds_pct(
    budget_mib: u64,
    spilled_bytes: u64,
    spill_debt: u64,
) -> (u64, u64) {
    if !is_significant_spill(spilled_bytes, spill_debt)
        && budget_mib >= LARGE_DISCRETE_VRAM_MIN_BUDGET_MIB
    {
        (
            LARGE_MIDFRAME_DEMOTE_TRIGGER_PCT,
            LARGE_MIDFRAME_DEMOTE_TARGET_PCT,
        )
    } else {
        (MIDFRAME_DEMOTE_TRIGGER_PCT, MIDFRAME_DEMOTE_TARGET_PCT)
    }
}

/// Returns `(trigger_pct, target_pct)` for `track_sampled_texture` demotion.
const fn sampler_demote_thresholds_pct(
    budget_mib: u64,
    spilled_bytes: u64,
    spill_debt: u64,
) -> (u64, u64) {
    if !is_significant_spill(spilled_bytes, spill_debt)
        && budget_mib >= LARGE_DISCRETE_VRAM_MIN_BUDGET_MIB
    {
        (
            LARGE_PROACTIVE_DEMOTE_TRIGGER_PCT,
            LARGE_PROACTIVE_DEMOTE_TARGET_PCT,
        )
    } else {
        (SAMPLER_DEMOTE_TRIGGER_PCT, PROACTIVE_DEMOTE_TARGET_PCT)
    }
}

/// Whether `format` is a depth/stencil or floating-point render-target format
/// (prioritized ahead of sampled/ASTC textures for Layer-2 system-RAM demotion).
const fn is_depth_or_float_rt_format(format: Format) -> bool {
    format.is_depth_or_stencil()
        || matches!(
            format,
            Format::R16Float
                | Format::R32Float
                | Format::R16G16Float
                | Format::R32G32Float
                | Format::R16G16B16Float
                | Format::R32G32B32Float
                | Format::R16G16B16A16Float
                | Format::R32G32B32A32Float
                | Format::R11G11B10Float
                | Format::R9G9B9E5Float
        )
}

/// Idle times required by VRAM pressure on non-spilling discrete GPUs. ASTC
/// textures get far longer because loading them again means decoding them on the CPU.
const PRESSURE_LIMITS: IdleLimits = IdleLimits {
    render_target: 60,
    sampled: 120,
    astc: 720,
    max_reload_doublings: 3,
};
/// Tighter RT idle times kept under low-VRAM (`<= SMALL_HEADROOM_MAX_BUDGET_MIB`)
/// or active VRAM spill (`spilled > 0`).
const LOW_VRAM_PRESSURE_LIMITS: IdleLimits = IdleLimits {
    render_target: 16,
    sampled: 120,
    astc: 720,
    max_reload_doublings: 3,
};
/// First-pass pressure tier that evicts cold render targets, non-ASTC sampled
/// textures, and long-idle (`>= 1800` frames) ASTC textures BEFORE falling back
/// to evicting 720-frame ASTC textures that cost 1ms+ each to CPU-decode on reload.
const ASTC_DEFERRED_PRESSURE_LIMITS: IdleLimits = IdleLimits {
    render_target: 60,
    sampled: 120,
    astc: 1800,
    max_reload_doublings: 3,
};
/// Tighter first-pass pressure tier used under low-VRAM or active spill.
const LOW_VRAM_ASTC_DEFERRED_PRESSURE_LIMITS: IdleLimits = IdleLimits {
    render_target: 16,
    sampled: 120,
    astc: 1800,
    max_reload_doublings: 3,
};
/// Idle times required once VRAM is nearly full (strictly tighter than [`PRESSURE_LIMITS`]).
const SEVERE_PRESSURE_LIMITS: IdleLimits = IdleLimits {
    render_target: 12,
    sampled: 90,
    astc: 600,
    max_reload_doublings: 3,
};
/// Idle times required while VRAM is spilling into system memory (strictly tighter
/// than [`SEVERE_PRESSURE_LIMITS`]).
const SPILL_PRESSURE_LIMITS: IdleLimits = IdleLimits {
    render_target: 10,
    sampled: 85,
    astc: 480,
    max_reload_doublings: 3,
};

/// Idle times required to reclaim memory while there is enough VRAM, only because some
/// textures spilled earlier. Whatever was not used for this long is unlikely to be
/// loaded again soon. Render targets are redrawn rather than loaded, so they go sooner.
const RECLAIM_LIMITS: IdleLimits = IdleLimits {
    render_target: 60,
    sampled: 1800,
    astc: 3600,
    max_reload_doublings: 0,
};

/// How urgently VRAM has to be freed, in ascending order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PressureLevel {
    Reclaim,
    Normal,
    Severe,
    Spilling,
}

impl PressureLevel {
    /// The idle times to require one after the other until enough was freed.
    ///
    /// With a small budget, a few MiB make the difference between plenty of headroom and
    /// severe pressure. By itself that is no reason to evict a large texture that was in
    /// use a moment ago as long as there are smaller ones that nobody needs anymore.
    const fn limits(self) -> &'static [IdleLimits] {
        self.limits_for(0, 0, 0)
    }

    const fn limits_for(
        self,
        budget_mib: u64,
        spilled_bytes: u64,
        spill_debt: u64,
    ) -> &'static [IdleLimits] {
        let tight = is_significant_spill(spilled_bytes, spill_debt)
            || (budget_mib > 0 && budget_mib <= SMALL_HEADROOM_MAX_BUDGET_MIB);
        match (self, tight) {
            (Self::Reclaim, _) => &[RECLAIM_LIMITS],
            (Self::Normal, false) => &[ASTC_DEFERRED_PRESSURE_LIMITS, PRESSURE_LIMITS],
            (Self::Normal, true) => &[
                LOW_VRAM_ASTC_DEFERRED_PRESSURE_LIMITS,
                LOW_VRAM_PRESSURE_LIMITS,
            ],
            (Self::Severe, false) => &[
                ASTC_DEFERRED_PRESSURE_LIMITS,
                PRESSURE_LIMITS,
                SEVERE_PRESSURE_LIMITS,
            ],
            (Self::Severe, true) => &[
                LOW_VRAM_ASTC_DEFERRED_PRESSURE_LIMITS,
                LOW_VRAM_PRESSURE_LIMITS,
                SEVERE_PRESSURE_LIMITS,
            ],
            (Self::Spilling, _) => &[
                LOW_VRAM_ASTC_DEFERRED_PRESSURE_LIMITS,
                LOW_VRAM_PRESSURE_LIMITS,
                SEVERE_PRESSURE_LIMITS,
                SPILL_PRESSURE_LIMITS,
            ],
        }
    }
}

/// Idle times required of sampled textures that take `tracked` bytes, more than their
/// `budget`. The further they are over it, the sooner they go.
const fn sampler_budget_limits(tracked: u64, budget: u64) -> IdleLimits {
    let (idle, astc) = if tracked > budget / 2 * 3 {
        (30, 240)
    } else if tracked > budget / 4 * 5 {
        (30, 300)
    } else {
        (90, 600)
    };
    IdleLimits {
        render_target: idle,
        sampled: idle,
        astc,
        max_reload_doublings: 3,
    }
}

/// Bytes to free, given the used and available VRAM in MiB. Zero while there is
/// enough headroom: 22% of the budget, but at least 320 MiB and at most 1 GiB. Budgets
/// up to [`SMALL_HEADROOM_MAX_BUDGET_MIB`] only keep 15% (384 to 512 MiB) free, as
/// evicting their working set costs more than it saves. Less would not do, because
/// [`is_severe_pressure`] starts at 8% and the backend moves sampled textures to system
/// memory once less than 192 MiB are free: cold textures have to go well before that.
/// Freeing a little more than that avoids starting over with the next texture.
const fn vram_deficit_bytes(used_mib: u64, budget_mib: u64) -> u64 {
    if budget_mib == 0 {
        return 0;
    }
    let is_small = budget_mib <= SMALL_HEADROOM_MAX_BUDGET_MIB;
    let (percent, min, max) = if is_small {
        (8, 224, 288)
    } else {
        (22, 320, 1024)
    };
    let mut headroom = budget_mib * percent / 100;
    if headroom < min {
        headroom = min;
    } else if headroom > max {
        headroom = max;
    }
    if used_mib + headroom <= budget_mib {
        return 0;
    }
    let (slack_percent, max_slack) = if is_small { (1, 32) } else { (6, 256) };
    let slack = budget_mib * slack_percent / 100;
    let goal = headroom + if slack < max_slack { slack } else { max_slack };
    (used_mib + goal - budget_mib) * 1024 * 1024
}

/// Whether VRAM is full enough that waiting any longer risks spilling.
/// Small budgets get there well before the last 192 MiB, which the backend reserves for
/// render targets.
const fn is_severe_pressure(used_mib: u64, budget_mib: u64) -> bool {
    if budget_mib == 0 {
        return false;
    }
    if used_mib >= budget_mib {
        return true;
    }
    if budget_mib <= SMALL_HEADROOM_MAX_BUDGET_MIB {
        used_mib * 100 >= budget_mib * 96 || budget_mib.saturating_sub(used_mib) < 128
    } else {
        used_mib >= budget_mib * 92 / 100 || used_mib + 192 > budget_mib
    }
}

/// Estimate the host BC7 byte footprint of an ASTC texture (1 byte/texel, +1/3 for mipmaps).
fn estimated_astc_bc7_bytes(info: &TextureInfo) -> u64 {
    let base = u64::try_from(info.width.max(1))
        .unwrap_or(1)
        .saturating_mul(u64::try_from(info.height.max(1)).unwrap_or(1))
        .saturating_mul(u64::try_from(info.get_slices().max(1)).unwrap_or(1));
    if info.levels > 1 {
        base.saturating_add(base / 3)
    } else {
        base
    }
}

/// Physical host RAM threshold (`<= 18 GiB`, covering 12–16 GiB hosts) below
/// which Switch 2 (`Ampere`) titles trigger proactive ASTC BC7 recompression and
/// mip-0 drop earlier (at `TIGHT_HOST_RAM_PRESSURE_PCT`) and live `SysRAM`
/// demotion caps at `1_536 MiB` so guest DRAM + GPU driver backing allocations
/// never push the host into swap/zram, without burning CPU cycles on titles whose
/// working set fits comfortably in RAM and VRAM.
const TIGHT_HOST_RAM_BYTES: u64 = 18 * 1024 * 1024 * 1024;
/// Resident memory threshold (`58%`) for Switch 2 titles on `<= 18 GiB` hosts
/// (e.g. `~6.7 GiB` on an `11.6 GiB` host or `~9.3 GiB` on a `16 GiB` host —
/// keeps small titles at full speed while catching `8–12 GiB` working sets before
/// swap/zram thrashing).
const TIGHT_HOST_RAM_PRESSURE_PCT: u64 = 58;
/// Process resident memory percentage of physical host RAM above which ASTC BC7
/// recompression and mip-0 drop activate proactively on larger hosts.
const HOST_RAM_PRESSURE_PCT: u64 = 72;

/// Whether host physical RAM constraints warrant ASTC BC7 recompression and mip-0 drop.
const fn host_ram_triggers_astc_savings(
    host_ram_bytes: u64,
    resident_mib: u64,
    is_ampere: bool,
) -> bool {
    if host_ram_bytes == 0 {
        return false;
    }
    let host_ram_mib = host_ram_bytes / (1024 * 1024);
    let trigger_pct = if is_ampere && host_ram_bytes <= TIGHT_HOST_RAM_BYTES {
        TIGHT_HOST_RAM_PRESSURE_PCT
    } else {
        HOST_RAM_PRESSURE_PCT
    };
    host_ram_mib > 0 && resident_mib.saturating_mul(100) >= host_ram_mib.saturating_mul(trigger_pct)
}

/// Whether ASTC textures should be recompressed to BC7 although the user did not
/// enable it: immediately on small budgets (`<= 4.5 GiB`), at 70% on medium budgets
/// (`<= 5 GiB`), and on larger cards once VRAM is nearly full (`>= 80%`) or spilling
/// significantly (`>= 64 MiB`), so Switch 2 ASTC working sets do not overflow into swap.
const fn needs_auto_recompression(used_mib: u64, budget_mib: u64, spilled_bytes: u64) -> bool {
    if budget_mib == 0 {
        return false;
    }
    if budget_mib <= SMALL_HEADROOM_MAX_BUDGET_MIB {
        return true;
    }
    if budget_mib <= AUTO_RECOMPRESS_MAX_BUDGET_MIB {
        return spilled_bytes > 0 || used_mib * 100 >= budget_mib * 70;
    }
    spilled_bytes >= LARGE_CARD_RECOMPRESS_SPILL_BYTES
        || used_mib * 100 >= budget_mib * LARGE_CARD_RECOMPRESS_TRIGGER_PCT
}

/// Whether `RYUJINX_NO_AUTO_RECOMPRESS=1` turns off automatic recompression.
fn auto_recompression_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED
        .get_or_init(|| std::env::var_os("RYUJINX_NO_AUTO_RECOMPRESS").is_some_and(|v| v == "1"))
}

/// `RYUJINX_ASTC_MIP_DROP`: `0` never leaves out the first level of ASTC textures, and `1`
/// does regardless of the VRAM budget.
fn astc_mip_drop_override() -> Option<bool> {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let value = std::env::var("RYUJINX_ASTC_MIP_DROP").ok()?;
        match value.trim().to_ascii_lowercase().as_str() {
            "0" | "false" => Some(false),
            "1" | "true" => Some(true),
            _ => None,
        }
    })
}

/// A texture stored in the cache's range index, pairing the shared texture with
/// a snapshot of its guest range (the [`MultiRangeItem`] key). The snapshot is
/// refreshed when the texture is re-added after a remap.
struct CachedTexture<R: Renderer> {
    texture: Arc<Texture<R>>,
    range: MultiRange,
}

/// Memory layout of one side of a DMA copy, in units of its `bpp` bytes.
struct DmaLayout {
    bpp: i32,
    stride: i32,
    height: i32,
    x_count: i32,
    y_count: i32,
    linear: bool,
    gob_blocks_in_y: i32,
    gob_blocks_in_z: i32,
}

impl DmaLayout {
    /// Whether the copy covers all of `tex`, an uncompressed texture with a single layer
    /// and level that starts at the physical `address`.
    fn is_whole_texture<R: Renderer>(&self, tex: &Texture<R>, address: u64) -> bool {
        let info = tex.info();
        let format = info.format_info;

        if info.get_slices() > 1 || info.levels > 1 || format.is_compressed() {
            return false;
        }
        if tex.range().get_sub_range(0).address() != address {
            return false;
        }

        if self.linear {
            info.is_linear && info.stride == self.stride && self.y_count == info.height
        } else {
            let size_match = self.x_count * self.bpp
                == info.width * i32::from(format.bytes_per_pixel)
                && self.height == info.height;
            let format_match = !info.is_linear
                && info.gob_blocks_in_y == self.gob_blocks_in_y
                && info.gob_blocks_in_z == self.gob_blocks_in_z;
            size_match && format_match
        }
    }
}

/// Part of a block-linear surface that a DMA copy accesses.
///
/// Columns are in bytes, as only the texture knows how many of them make up a texel.
#[derive(Clone, Copy, Debug)]
pub struct DmaSubrect {
    /// Bytes per row of the whole surface.
    pub surface_width: i32,
    /// Block height of the surface in GOBs.
    pub gob_blocks_in_y: i32,
    /// Block depth of the surface in GOBs.
    pub gob_blocks_in_z: i32,
    /// First column.
    pub x: i32,
    /// First row.
    pub y: i32,
    /// Bytes per row.
    pub width: i32,
    /// Number of rows.
    pub height: i32,
}

/// The texture, and level of that, that matches a [`DmaLayout`].
enum DmaMatch<R: Renderer> {
    Missing,
    Unique(Arc<Texture<R>>, i32),
    /// It is unknown which one the guest is going to use.
    Ambiguous,
}

impl<R: Renderer> DmaMatch<R> {
    /// Add another match, which is ignored if it `is_same` as the previous one.
    fn add(
        &mut self,
        tex: &Arc<Texture<R>>,
        level: i32,
        is_same: impl Fn(&Arc<Texture<R>>, &Arc<Texture<R>>) -> bool,
    ) {
        match self {
            Self::Missing => *self = Self::Unique(Arc::clone(tex), level),
            Self::Unique(prev, _) if !is_same(prev, tex) => *self = Self::Ambiguous,
            Self::Unique(..) | Self::Ambiguous => {}
        }
    }
}

// Manual `Clone` (deriving would wrongly require `R: Clone`).
impl<R: Renderer> Clone for CachedTexture<R> {
    fn clone(&self) -> Self {
        Self {
            texture: Arc::clone(&self.texture),
            range: self.range.clone(),
        }
    }
}

impl<R: Renderer> MultiRangeItem for CachedTexture<R> {
    fn range(&self) -> &MultiRange {
        &self.range
    }
}

impl<R: Renderer> PartialEq for CachedTexture<R> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.texture, &other.texture)
    }
}

/// Parameters for [`TextureCache::find_or_create_texture_for_copy`], the
/// 2D-engine blit texture lookup. Bundles the boolean/format/hint arguments of
/// the C# `FindOrCreateTexture(.., ulong offset, FormatInfo, bool depthAlias,
/// bool shouldCreate, bool preferScaling, Size sizeHint)` overload.
#[derive(Clone, Copy)]
pub struct CopyTextureParams {
    /// Offset added to the packed GPU address of the copy texture.
    pub offset: u64,
    /// Format information of the copy texture.
    pub format_info: FormatInfo,
    /// Allow aliasing between colour and depth formats.
    pub depth_alias: bool,
    /// Create a new texture if none is found in the cache.
    pub should_create: bool,
    /// Scale the texture from the start.
    pub prefer_scaling: bool,
    /// Minimum used-width hint, fed to the GOB-minimum-width heuristic.
    pub size_hint_width: i32,
    /// When `true`, caller will immediately overwrite or manually synchronize
    /// the returned texture (skips redundant CPU->GPU upload before full 2D overwrite).
    pub skip_sync: bool,
    /// When `true`, passes `TextureSearchFlags::DISCARD_DATA` to
    /// `find_or_create_texture` so newly created or matched full-overwrite
    /// destinations skip uploading stale guest RAM before the GPU blit clobbers
    /// every pixel.
    pub discard_data: bool,
}

/// Maximum number of dormant lifted `Target::TextureBuffer` views retained
/// in `TextureCache::tbo_reuse` (0 MiB VRAM — only lightweight host
/// `VkBufferView` handles).
const TBO_REUSE_CACHE_CAP: usize = 8192;

/// Exact lookup key for a clean `Target::TextureBuffer` parked in
/// `TboReuseCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TboReuseKey {
    pa_base: u64,
    gpu_address: u64,
    width: i32,
    stride: i32,
    format: Format,
    bytes_per_pixel: u8,
    packed_attrs: u32,
}

impl TboReuseKey {
    #[inline]
    fn from_info(pa_base: u64, info: &TextureInfo) -> Self {
        let packed_attrs = u32::from(info.is_linear)
            | ((info.depth_stencil_mode as u32) << 1)
            | ((info.swizzle_r as u32) << 4)
            | ((info.swizzle_g as u32) << 8)
            | ((info.swizzle_b as u32) << 12)
            | ((info.swizzle_a as u32) << 16);
        Self {
            pa_base,
            gpu_address: info.gpu_address,
            width: info.width,
            stride: info.stride,
            format: info.format_info.format,
            bytes_per_pixel: info.format_info.bytes_per_pixel,
            packed_attrs,
        }
    }

    #[inline]
    fn from_texture<R: Renderer>(tex: &Texture<R>) -> Self {
        let info = tex.info();
        Self::from_info(tex.range().base_address(), &info)
    }
}

/// Bounded O(1)-lookup LRU reuse cache for clean `Target::TextureBuffer`
/// textures evicted from rotating TIC pool slots, keeping their host
/// `VkBufferView` handles warm without touching `AutoDeleteCache`'s VRAM budget.
struct TboReuseCache<R: Renderer> {
    cap: usize,
    entries: HashMap<TboReuseKey, (Arc<Texture<R>>, u64)>,
    uid_to_key: HashMap<u64, TboReuseKey>,
    lru_order: VecDeque<(u64, u64)>,
    next_stamp: u64,
}

impl<R: Renderer> TboReuseCache<R> {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: HashMap::new(),
            uid_to_key: HashMap::new(),
            lru_order: VecDeque::new(),
            next_stamp: 1,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    const fn next_stamp(&mut self) -> u64 {
        let s = self.next_stamp;
        let next = s.wrapping_add(1);
        self.next_stamp = if next == 0 { 1 } else { next };
        s
    }

    /// Inserts or refreshes `tex` in the reuse cache, holding +1 reference
    /// count on fresh insertion. Returns any displaced or LRU-evicted textures
    /// whose reuse-cache reference must be released by the caller.
    fn insert_or_touch(&mut self, tex: &Arc<Texture<R>>) -> Vec<Arc<Texture<R>>> {
        let mut evicted = Vec::new();
        let uid = tex.uid();
        if let Some(&key) = self.uid_to_key.get(&uid) {
            if self.entries.contains_key(&key) {
                let s = self.next_stamp();
                if let Some((_, stamp)) = self.entries.get_mut(&key) {
                    *stamp = s;
                }
                self.lru_order.push_back((uid, s));
                self.maybe_compact_lru();
                return evicted;
            }
            self.uid_to_key.remove(&uid);
        }

        let key = TboReuseKey::from_texture(tex);
        if let Some((old, _)) = self.entries.remove(&key) {
            let old_uid = old.uid();
            self.uid_to_key.remove(&old_uid);
            old.set_in_tbo_reuse_cache(false);
            evicted.push(old);
        }

        let s = self.next_stamp();
        tex.increment_reference_count();
        tex.set_in_tbo_reuse_cache(true);
        self.entries.insert(key, (Arc::clone(tex), s));
        self.uid_to_key.insert(uid, key);
        self.lru_order.push_back((uid, s));

        while self.entries.len() > self.cap {
            let Some((ev_uid, ev_stamp)) = self.lru_order.pop_front() else {
                break;
            };
            let Some(&ev_key) = self.uid_to_key.get(&ev_uid) else {
                continue;
            };
            let is_live_oldest = self
                .entries
                .get(&ev_key)
                .is_some_and(|(t, st)| t.uid() == ev_uid && *st == ev_stamp);
            if !is_live_oldest {
                continue;
            }
            self.uid_to_key.remove(&ev_uid);
            if let Some((ev_tex, _)) = self.entries.remove(&ev_key) {
                ev_tex.set_in_tbo_reuse_cache(false);
                evicted.push(ev_tex);
            }
        }
        self.maybe_compact_lru();
        evicted
    }

    fn maybe_compact_lru(&mut self) {
        if self.lru_order.len() <= self.cap.saturating_mul(4) {
            return;
        }
        let entries = &self.entries;
        let uid_to_key = &self.uid_to_key;
        self.lru_order.retain(|&(uid, stamp)| {
            uid_to_key
                .get(&uid)
                .and_then(|k| entries.get(k))
                .is_some_and(|(t, st)| t.uid() == uid && *st == stamp)
        });
    }

    /// Removes `uid` from the reuse cache without touching its reference count
    /// (caller transfers/drops the reuse-cache reference).
    fn remove_by_uid(&mut self, uid: u64) -> Option<Arc<Texture<R>>> {
        let key = self.uid_to_key.remove(&uid)?;
        let (tex, _) = self.entries.remove(&key)?;
        tex.set_in_tbo_reuse_cache(false);
        Some(tex)
    }

    #[inline]
    fn find_fast(
        &self,
        address: u64,
        info: &TextureInfo,
        flags: TextureSearchFlags,
        memory_manager: &crate::memory::MemoryManager,
    ) -> Option<Arc<Texture<R>>> {
        let key = TboReuseKey::from_info(address, info);
        let (tex, _) = self.entries.get(&key)?;
        if tex.is_disposed()
            || tex.is_exact_match(info, flags) == TextureMatchQuality::NoMatch
            || tex.info().gpu_address != info.gpu_address
            || tex.changed_mapping()
            || !tex.is_va_mapping_unchanged(memory_manager)
        {
            return None;
        }
        Some(Arc::clone(tex))
    }

    #[inline]
    fn find_with_range(
        &self,
        address: u64,
        info: &TextureInfo,
        flags: TextureSearchFlags,
        range: Option<&MultiRange>,
    ) -> Option<Arc<Texture<R>>> {
        let key = TboReuseKey::from_info(address, info);
        let (tex, _) = self.entries.get(&key)?;
        if tex.is_disposed() || tex.is_exact_match(info, flags) == TextureMatchQuality::NoMatch {
            return None;
        }
        if let Some(range) = range {
            if !tex.range_equals(range) {
                return None;
            }
        } else if tex.info().gpu_address != info.gpu_address || tex.changed_mapping() {
            return None;
        }
        Some(Arc::clone(tex))
    }

    /// Evicts and returns every dormant TBO overlapping `unmapped`.
    fn evict_overlapping(&mut self, unmapped: &MultiRange) -> Vec<Arc<Texture<R>>> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let mut to_remove: Vec<TboReuseKey> = Vec::new();
        for (&key, (tex, _)) in &self.entries {
            if tex.is_disposed() || tex.range().overlaps_with(unmapped) {
                to_remove.push(key);
            }
        }
        let mut evicted = Vec::with_capacity(to_remove.len());
        for key in to_remove {
            if let Some((tex, _)) = self.entries.remove(&key) {
                self.uid_to_key.remove(&tex.uid());
                tex.set_in_tbo_reuse_cache(false);
                evicted.push(tex);
            }
        }
        evicted
    }

    /// Drains all entries for shutdown disposal.
    fn drain_all(&mut self) -> Vec<Arc<Texture<R>>> {
        self.uid_to_key.clear();
        self.lru_order.clear();
        self.entries
            .drain()
            .map(|(_, (tex, _))| {
                tex.set_in_tbo_reuse_cache(false);
                tex
            })
            .collect()
    }
}

/// Maximum number of dormant lifted native sparse virtual textures retained in
/// `TextureCache::sparse_reuse` so rotating TIC ring wraps do not dispose and
/// recreate multi-GiB sparse `VkImage`s + re-decode all mapped tiles.
const SPARSE_REUSE_CACHE_CAP: usize = 16;

/// Idle frame TTL after which a dormant sparse virtual texture parked in
/// `TextureCache::sparse_reuse` is evicted during frame-boundary maintenance.
const SPARSE_REUSE_IDLE_TTL_FRAMES: u64 = 180;

struct SparseReuseEntry<R: Renderer> {
    texture: Arc<Texture<R>>,
    last_used_frame: u64,
}

/// Bounded LRU + idle-TTL reuse cache for dormant native sparse virtual
/// textures lifted from overwritten TIC pool slots (capped at
/// [`SPARSE_REUSE_CACHE_CAP`], evicted on idle TTL at `present()` and under
/// VRAM pressure trim to preserve 4 GiB GTX 1650 VRAM/RAM caps).
struct SparseReuseCache<R: Renderer> {
    cap: usize,
    entries: Vec<SparseReuseEntry<R>>,
}

impl<R: Renderer> SparseReuseCache<R> {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inserts or refreshes `tex` in the sparse reuse cache, holding +1
    /// reference count on fresh insertion. Returns any LRU-evicted textures
    /// whose reuse-cache reference must be released by the caller.
    fn insert_or_touch(&mut self, tex: &Arc<Texture<R>>, cur_frame: u64) -> Vec<Arc<Texture<R>>> {
        let mut evicted = Vec::new();
        let uid = tex.uid();
        if let Some(pos) = self.entries.iter().position(|e| e.texture.uid() == uid) {
            let mut entry = self.entries.remove(pos);
            entry.last_used_frame = cur_frame;
            self.entries.push(entry);
            return evicted;
        }

        tex.increment_reference_count();
        tex.set_in_sparse_reuse_cache(true);
        self.entries.push(SparseReuseEntry {
            texture: Arc::clone(tex),
            last_used_frame: cur_frame,
        });

        while self.entries.len() > self.cap {
            let oldest_idx = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|&(_, e)| e.last_used_frame)
                .map_or(0, |(i, _)| i);
            let removed = self.entries.remove(oldest_idx);
            removed.texture.set_in_sparse_reuse_cache(false);
            evicted.push(removed.texture);
        }
        evicted
    }

    /// Refreshes `last_used_frame` (and MRU position) for a dormant sparse VT
    /// observed by `find_existing_sparse_texture`.
    fn touch_by_uid(&mut self, uid: u64, cur_frame: u64) {
        if let Some(pos) = self.entries.iter().position(|e| e.texture.uid() == uid) {
            let mut entry = self.entries.remove(pos);
            entry.last_used_frame = cur_frame;
            self.entries.push(entry);
        }
    }

    /// Removes `uid` from the reuse cache without touching its reference count
    /// (caller releases the reuse-cache hold after pool ownership is taken).
    fn remove_by_uid(&mut self, uid: u64) -> Option<Arc<Texture<R>>> {
        let pos = self.entries.iter().position(|e| e.texture.uid() == uid)?;
        let entry = self.entries.remove(pos);
        entry.texture.set_in_sparse_reuse_cache(false);
        Some(entry.texture)
    }

    /// Evicts and returns all entries that are disposed or idle for at least
    /// `ttl_frames`.
    fn evict_idle(&mut self, cur_frame: u64, ttl_frames: u64) -> Vec<Arc<Texture<R>>> {
        let mut evicted = Vec::new();
        let mut i = 0;
        while i < self.entries.len() {
            let expired = self.entries[i].texture.is_disposed()
                || cur_frame.saturating_sub(self.entries[i].last_used_frame) >= ttl_frames;
            if expired {
                let entry = self.entries.remove(i);
                entry.texture.set_in_sparse_reuse_cache(false);
                evicted.push(entry.texture);
            } else {
                i += 1;
            }
        }
        evicted
    }

    /// Evicts up to `max_count` oldest dormant entries under VRAM pressure.
    fn evict_oldest(&mut self, max_count: usize) -> Vec<Arc<Texture<R>>> {
        let to_evict = max_count.min(self.entries.len());
        let mut evicted = Vec::with_capacity(to_evict);
        for _ in 0..to_evict {
            let oldest_idx = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|&(_, e)| e.last_used_frame)
                .map_or(0, |(i, _)| i);
            let entry = self.entries.remove(oldest_idx);
            entry.texture.set_in_sparse_reuse_cache(false);
            evicted.push(entry.texture);
        }
        evicted
    }

    /// Drains all entries for shutdown disposal.
    fn drain_all(&mut self) -> Vec<Arc<Texture<R>>> {
        self.entries
            .drain(..)
            .map(|e| {
                e.texture.set_in_sparse_reuse_cache(false);
                e.texture
            })
            .collect()
    }
}

/// Tracked live sparse virtual texture entry with per-texture DMA dirty
/// generation so [`TextureCache::sync_sparse_textures`] skips locking untouched
/// sparse textures when a DMA write only dirtied specific VA spans.
struct SparseTextureEntry<R: Renderer> {
    texture: Weak<Texture<R>>,
    base_va: u64,
    total_size: u64,
    l0_start: usize,
    l0_end: usize,
    dma_dirty_gen: AtomicU64,
    last_dma_dirty_gen: u64,
}

/// Cached sorted, merged physical intervals for [`TextureCache::collect_large_block_linear_pa_ranges`],
/// keyed by `TextureCache::large_bl_gen` so repeated BDA remaps avoid rescanning
/// and re-sorting all cached textures.
struct LargeBlRangeCache {
    cached_gen: u64,
    intervals_scratch: Vec<(u64, u64)>,
    merged: Vec<(u64, u64)>,
    #[cfg(test)]
    rebuilds: u64,
}

impl LargeBlRangeCache {
    const fn new() -> Self {
        Self {
            cached_gen: u64::MAX,
            intervals_scratch: Vec::new(),
            merged: Vec::new(),
            #[cfg(test)]
            rebuilds: 0,
        }
    }
}

/// How much of a texture's guest memory belongs to textures that the GPU modified later.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Superseded {
    No,
    /// At least half of it does, and it is a render target. It is unlikely to be used
    /// again, but the rest of it still has the only copy of its data.
    Mostly,
    /// All of it does, so its content can be dropped.
    Fully,
}

/// The central texture cache: indexes textures by guest memory range (for
/// overlap queries) and owns the [`AutoDeleteCache`] that governs their
/// lifetime. Corresponds to C# `TextureCache`.
pub struct TextureCache<R: Renderer> {
    context: Arc<GpuContext<R>>,
    physical_memory: Arc<PhysicalMemory>,
    /// Textures indexed by guest range, for overlap lookups.
    textures: MultiRangeList<CachedTexture<R>>,
    /// Bounded LRU reuse cache for clean dormant `Target::TextureBuffer` views
    /// lifted from rotating TIC slots (0 MiB VRAM).
    tbo_reuse: TboReuseCache<R>,
    /// Bounded LRU + idle-TTL reuse cache for dormant native sparse virtual
    /// textures lifted from overwritten TIC slots (prevents dispose-and-recreate
    /// storms while evicting on 180-frame idle TTL and VRAM pressure).
    sparse_reuse: SparseReuseCache<R>,
    /// Textures whose GPU VA mappings have been unmapped/partially mapped at
    /// least once, so subsequent remaps refresh their pool references (mirrors
    /// C# `TextureCache._partiallyMappedTextures`).
    partially_mapped_textures: Vec<Weak<Texture<R>>>,
    /// The automatic-deletion (LRU) cache governing texture lifetime.
    cache: AutoDeleteCache<R>,
    /// Monotonic counter bumped when a large (`>= 1 MiB`) block-linear texture
    /// enters or leaves the range index (used by `BdaPageTable` to avoid pinning
    /// gigabytes of swizzled texture DRAM as zero-copy BDA host slabs).
    large_bl_gen: u64,
    /// Cached output of [`Self::collect_large_block_linear_pa_ranges`] keyed by
    /// `large_bl_gen`.
    large_bl_pa_cache: Mutex<LargeBlRangeCache>,
    /// Reusable list of the textures that [`Self::for_each_newer_overlap`] has visited.
    superseded_scratch: Mutex<Vec<u64>>,
    /// Monotonic counter bumped whenever a texture enters the range index.
    index_gen: u64,
    /// Per-64 MiB physical-address bucket generation counters, bumped whenever
    /// a texture enters or leaves the range index in that 64 MiB physical region
    /// (or cleared on cache dispose).
    gen_by_64m: [u64; 64],
    /// Monotonic generation bumped only when render-target / overlapping texture
    /// lookups in `StateUpdater` could change (new non-sampler texture, new
    /// overlapping texture, unmap overlap, or non-disposed removal), avoiding
    /// RT cache thrashing from unrelated sampled-texture pool evictions.
    rt_cache_gen: u64,
    /// Live native sparse virtual textures (`SPARSE_BINDING | SPARSE_RESIDENCY`)
    /// paired with their immutable VA span, `[l0_start, l0_end]` 64 MiB L0 range,
    /// and per-texture DMA dirty generation.
    sparse_textures: Vec<SparseTextureEntry<R>>,
    /// Unique L0 page-table slot indices (64 MiB VA regions) covered by live
    /// `sparse_textures` paired with their last observed `l0_generation`, so
    /// unrelated GPU VA remaps skip locking every sparse texture.
    sparse_l0_slots: Vec<(usize, u64)>,
    /// Last `MemoryManager::remap_generation()` observed by `sync_sparse_textures`.
    last_sparse_remap_gen: u64,
    /// Last `global_sparse_dirty_gen()` observed by `sync_sparse_textures`.
    last_sparse_dirty_gen: u64,
    /// Total per-texture DMA dirty bumps recorded by [`Self::invalidate_sparse_va_range`].
    sparse_dma_dirty_bumps: AtomicU64,
    /// Last `sparse_dma_dirty_bumps` observed by `sync_sparse_textures`.
    last_sparse_dma_dirty_bumps: u64,
    /// Storage textures (>= 64 KiB) that are kept alive by texture pools rather than
    /// by `cache`, for eviction under VRAM pressure: sampled textures, and render
    /// targets that left `cache` while still in a pool.
    sampler_lru: VecDeque<(Weak<Texture<R>>, u64)>,
    /// Approximate total host bytes tracked in `sampler_lru`.
    sampler_lru_bytes: u64,
    /// Soft host VRAM budget for sampled pool textures (tuned by `VramUsageMode`).
    sampler_budget_bytes: u64,
    /// Presented frame at which `sampler_lru` was last purged of dead entries.
    last_sampler_purge_frame: u64,
    /// Live spilled VRAM bytes at the last pressure check; an increase adds to
    /// `spill_debt`, which is made room for no matter what is in flight.
    last_observed_spill_bytes: u64,
    /// When the spill last grew, and how much of what did not fit into VRAM since then
    /// has not been made room for yet.
    spill_debt: Option<(Instant, u64)>,
    spill_history: SpillHistory,
    direct_restores: DirectRestores,
    /// What was evicted during the current [`TRIM_SETTLE_TIME`].
    trim_in_flight: Option<TrimInFlight>,
    /// Last presented frame at which [`Self::proactive_frame_boundary_demote`] ran.
    last_proactive_demote_frame: u64,
    proactive_demote_exhausted: Option<ExhaustedDemote>,
    /// Last presented frame at which periodic host-RAM cache trimming ran.
    last_host_ram_trim_frame: u64,
    /// Lightweight 1-frame settle state for proactive system-RAM demotion.
    proactive_demote_in_flight: Option<ProactiveDemoteInFlight>,
    /// Presented frame tracked by [`Self::midframe_ph_passes_count`].
    midframe_ph_passes_frame: u64,
    /// Number of mid-frame `make_room_at` (`wanted == 0`) reclaim passes
    /// executed during [`Self::midframe_ph_passes_frame`].
    midframe_ph_passes_count: u8,
    /// Frame at which too few cold textures were found, and the level whose
    /// [`PressureLevel::limits`] applied.
    trim_exhausted: Option<(u64, PressureLevel)>,
    /// What was evicted recently, to notice when that was a mistake.
    evictions: EvictionHistory,
    /// Whether a small VRAM budget, or pressure on it, turned on recompression of new ASTC
    /// textures. Stays on for the session, as turning it off again would refill VRAM.
    auto_recompress: bool,
    /// Total physical host RAM reported at [`Self::initialize`] (0 if unknown).
    host_ram_bytes: u64,
    /// Presented frame when [`Self::prepare_direct_scan_eviction`] /
    /// [`Self::make_room_at`] last ran a VRAM pressure trim pass.
    direct_scan_last_evict_frame: u64,
    /// Cumulative host VRAM bytes newly allocated since the last
    /// [`Self::make_room_at`] trim pass; triggers an immediate check once
    /// `>= 16 MiB` even within the same frame.
    direct_scan_vram_alloc_bytes_unseen: u64,
    /// Whether the most recent [`Self::make_room_at`] observed critical
    /// (`Severe` / `Spilling`) VRAM pressure so direct-scan eviction throttling
    /// tightens its unseen-alloc threshold to `4 MiB` (4 GiB GTX 1650 safety).
    direct_scan_last_pressure_critical: bool,
    /// Deferred flag set when `batch_direct_scan == true` evicts a superseded
    /// placeholder so [`Self::purge_untracked_entries`] runs ONCE at the end of
    /// the direct scan batch via [`Self::finish_direct_scan_batch`].
    direct_scan_needs_purge_untracked: bool,
}

impl<R: Renderer> TextureCache<R> {
    /// Create an empty texture cache for the given context/memory.
    #[must_use]
    pub fn new(context: Arc<GpuContext<R>>, physical_memory: Arc<PhysicalMemory>) -> Self {
        let sampler_budget_bytes =
            Self::sampler_budget_for_mode(context.config().vram_usage_mode, 0);
        Self {
            context,
            physical_memory,
            textures: MultiRangeList::new(),
            tbo_reuse: TboReuseCache::new(TBO_REUSE_CACHE_CAP),
            sparse_reuse: SparseReuseCache::new(SPARSE_REUSE_CACHE_CAP),
            partially_mapped_textures: Vec::new(),
            cache: AutoDeleteCache::new(),
            large_bl_gen: 0,
            large_bl_pa_cache: Mutex::new(LargeBlRangeCache::new()),
            superseded_scratch: Mutex::new(Vec::new()),
            index_gen: 0,
            gen_by_64m: [0; 64],
            rt_cache_gen: 1,
            sparse_textures: Vec::new(),
            sparse_l0_slots: Vec::new(),
            last_sparse_remap_gen: u64::MAX,
            last_sparse_dirty_gen: u64::MAX,
            sparse_dma_dirty_bumps: AtomicU64::new(0),
            last_sparse_dma_dirty_bumps: 0,
            sampler_lru: VecDeque::new(),
            sampler_lru_bytes: 0,
            sampler_budget_bytes,
            last_sampler_purge_frame: u64::MAX,
            last_observed_spill_bytes: 0,
            spill_debt: None,
            spill_history: SpillHistory::default(),
            direct_restores: DirectRestores::default(),
            trim_in_flight: None,
            last_proactive_demote_frame: u64::MAX,
            proactive_demote_exhausted: None,
            last_host_ram_trim_frame: 0,
            proactive_demote_in_flight: None,
            midframe_ph_passes_frame: u64::MAX,
            midframe_ph_passes_count: 0,
            trim_exhausted: None,
            evictions: EvictionHistory::default(),
            auto_recompress: false,
            host_ram_bytes: 0,
            direct_scan_last_evict_frame: u64::MAX,
            direct_scan_vram_alloc_bytes_unseen: 0,
            direct_scan_last_pressure_critical: false,
            direct_scan_needs_purge_untracked: false,
        }
    }

    const fn sampler_budget_for_mode(
        mode: crate::graphics_config::VramUsageMode,
        maximum_gpu_memory: u64,
    ) -> u64 {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let very_low_vram = maximum_gpu_memory > 0 && maximum_gpu_memory <= VERY_LOW_VRAM_BYTES;
        let mid_vram = maximum_gpu_memory > 6 * GIB && maximum_gpu_memory <= 12 * GIB;
        let (pct, min_cap, max_cap) = match mode {
            crate::graphics_config::VramUsageMode::Conservative => {
                if very_low_vram {
                    (40u64, 768 * MIB, 1536 * MIB)
                } else {
                    (30u64, 512 * MIB, 1536 * MIB)
                }
            }
            crate::graphics_config::VramUsageMode::Balanced => {
                if very_low_vram {
                    // No minimum, as render targets and buffers need the rest.
                    (44u64, 0, 1536 * MIB)
                } else if mid_vram {
                    // 8-12 GiB cards (e.g. 11 GiB 1080 Ti): scale sampler budget to
                    // `min(44% VRAM, 4,608 MiB)` while leaving `<= 6 GiB` cards unchanged.
                    (44u64, 1024 * MIB, 4608 * MIB)
                } else {
                    (50u64, 1024 * MIB, 3584 * MIB)
                }
            }
            crate::graphics_config::VramUsageMode::Aggressive => (65u64, 1536 * MIB, 5120 * MIB),
            crate::graphics_config::VramUsageMode::HighEnd => (80u64, 2048 * MIB, 10240 * MIB),
        };
        if maximum_gpu_memory == 0 {
            return max_cap;
        }
        let scaled = (maximum_gpu_memory / 100).saturating_mul(pct);
        if scaled < min_cap {
            min_cap
        } else if scaled > max_cap {
            max_cap
        } else {
            scaled
        }
    }

    /// GPU memory to size the caches for, given the budget that `VK_EXT_memory_budget`
    /// reports (0 if unknown).
    ///
    /// The driver and other processes take a large part of a small card, so that is less
    /// than `maximum_gpu_memory`. At least half of it is assumed, because the caches keep
    /// their size even if the budget was only low for a moment. Larger cards have enough
    /// left either way, and the modes above `Balanced` are meant to use all of it.
    fn effective_gpu_memory(
        mode: crate::graphics_config::VramUsageMode,
        maximum_gpu_memory: u64,
        live_budget_mib: u64,
    ) -> u64 {
        use crate::graphics_config::VramUsageMode::{Aggressive, HighEnd};

        if live_budget_mib == 0
            || maximum_gpu_memory > VERY_LOW_VRAM_BYTES
            || matches!(mode, Aggressive | HighEnd)
        {
            return maximum_gpu_memory;
        }
        live_budget_mib
            .saturating_mul(1024 * 1024)
            .clamp(maximum_gpu_memory / 2, maximum_gpu_memory)
    }

    /// Evict cold textures once VRAM runs low, as reported by `VK_EXT_memory_budget`,
    /// or more of it spills into system RAM. Called before creating a texture.
    ///
    /// Only as much as needed is evicted, starting with what occupies the most
    /// memory for the longest time. Emptying the caches down to a fixed size instead
    /// would throw out textures that are needed again a moment later, which then
    /// have to be uploaded and (for ASTC) decoded once more.
    ///
    /// `upcoming_bytes` is what the new texture takes, see [`Self::upcoming_target_bytes`].
    fn evict_for_vram_pressure(&mut self, upcoming_bytes: u64) {
        self.make_room_at(Instant::now(), upcoming_bytes);
    }

    #[cfg(test)]
    fn evict_for_vram_pressure_at(&mut self, now: Instant) {
        self.make_room_at(now, 0);
    }

    /// Bytes of VRAM that a new render target at `range` needs, if it is a large one.
    ///
    /// There may be enough headroom before it is created, but not after. The target then
    /// ends up in system RAM, where drawing to it is slow for as long as it exists.
    /// Sampled textures suffer far less from that. Where an equally large texture exists
    /// already, the new one most likely becomes a view of it, which takes no memory.
    ///
    /// Guest memory at `range` holds it at 1x, but both of its host dimensions are
    /// multiplied by the resolution scale with a `scale_mode` of `Scaled`.
    fn upcoming_target_bytes(
        &self,
        range: &MultiRange,
        is_sampler: bool,
        scale_mode: TextureScaleMode,
    ) -> u64 {
        let bytes = Self::range_byte_size(range);
        let host_bytes = if scale_mode == TextureScaleMode::Scaled {
            let scale = f64::from(self.context.effective_res_scale());
            (bytes as f64 * scale * scale) as u64
        } else {
            bytes
        };
        if is_sampler || host_bytes < MIN_UPCOMING_TARGET_BYTES {
            return 0;
        }
        let mut is_view = false;
        self.textures.for_each_overlap_multi(range, |cached| {
            is_view |=
                !cached.texture.is_disposed() && Self::range_byte_size(&cached.range) >= bytes;
        });
        if is_view { 0 } else { host_bytes }
    }

    /// Returns the bytes to free because textures did not fit into VRAM since the last
    /// time there was enough of it.
    ///
    /// What spilled stays in system RAM, no matter how much is evicted. Making room is
    /// only for the textures that come next, so each spilled byte counts once. Asking
    /// for all of them again and again would empty VRAM of textures that are still in
    /// use, which then have to be loaded over and over.
    fn update_spill_debt(&mut self, now: Instant, spilled: u64, headroom_known: bool) -> u64 {
        let growth = spilled.saturating_sub(self.last_observed_spill_bytes);
        self.last_observed_spill_bytes = spilled;
        let (since, debt) = self.spill_debt.unwrap_or((now, 0));
        let since = if growth > 0 { now } else { since };
        let debt = debt.saturating_add(growth).min(spilled);
        // By then the reported usage includes what made the textures spill, so it says
        // itself whether there still is too little VRAM.
        let is_outdated =
            headroom_known && now.saturating_duration_since(since) >= TRIM_SETTLE_TIME_SEVERE;
        self.spill_debt = (debt > 0 && !is_outdated).then_some((since, debt));
        self.spill_debt.map_or(0, |(_, debt)| debt)
    }

    /// The part of the spill that says something about the current VRAM pressure.
    fn recent_spill_bytes(&mut self) -> u64 {
        let renderer = self.context.renderer();
        let spilled = renderer.vram_spill_bytes();
        let (used_mib, budget_mib) = renderer.vram_usage_mib();
        let has_headroom = budget_mib > 0
            && self.effective_used_mib(used_mib, budget_mib, 0)
                <= budget_mib * LARGE_PROACTIVE_DEMOTE_TRIGGER_PCT / 100;
        let cur_frame = self.context.frame_number();
        let recent = self
            .spill_history
            .recent_bytes(spilled, cur_frame, has_headroom);
        if recent == 0 && spilled == self.last_observed_spill_bytes {
            // There has been room for it all this time.
            self.spill_debt = None;
        }
        recent
    }

    /// Bytes to free for the headroom of [`vram_deficit_bytes`].
    ///
    /// The backend holds blocks of VRAM that it divides among small textures and buffers.
    /// What is free in them counts as used, although the next ones go there. Evicting
    /// textures for it would mostly add more gaps to these blocks, not lower the usage.
    ///
    /// That only holds while there is no hurry. Large render targets need VRAM that is
    /// free outside of these blocks, and so does whatever comes next once VRAM is nearly
    /// full or textures spill. It also only holds for a part of the headroom, see
    /// [`MAX_REUSABLE_VRAM_MIB`] and [`SMALL_MAX_REUSABLE_VRAM_MIB`].
    fn effective_used_mib(&self, used_mib: u64, budget_mib: u64, upcoming_bytes: u64) -> u64 {
        let reusable_mib = if upcoming_bytes > 0
            || self.spill_debt.is_some()
            || (budget_mib > 0 && used_mib >= budget_mib)
        {
            0
        } else {
            let free = self.context.renderer().vram_suballocator_free_bytes();
            let max_mib = if budget_mib <= SMALL_HEADROOM_MAX_BUDGET_MIB {
                SMALL_MAX_REUSABLE_VRAM_MIB
            } else {
                MAX_REUSABLE_VRAM_MIB
            };
            (free / (1024 * 1024)).min(max_mib)
        };
        used_mib.saturating_sub(reusable_mib)
    }

    fn headroom_deficit_bytes(&self, used_mib: u64, budget_mib: u64, upcoming_bytes: u64) -> u64 {
        let effective_used_mib = self.effective_used_mib(used_mib, budget_mib, upcoming_bytes);
        vram_deficit_bytes(effective_used_mib, budget_mib)
    }

    /// Whether an evicted texture with `bytes` of data may be loaded again in this frame
    /// for the direct bindless arrays that use it.
    ///
    /// One of them always may, whatever its size, unless VRAM would have less headroom
    /// than evictions aim for. Otherwise the two would take turns forever.
    pub(crate) fn take_direct_restore_budget(&mut self, bytes: u64) -> bool {
        let cur_frame = self.context.frame_number();
        if self.direct_restores.frame != cur_frame {
            self.direct_restores = DirectRestores {
                frame: cur_frame,
                bytes: 0,
            };
        }
        let total = self.direct_restores.bytes.saturating_add(bytes);
        if (self.direct_restores.bytes > 0 && total > DIRECT_RESTORE_MAX_BYTES_PER_FRAME)
            || self.recent_spill_bytes() > 0
        {
            return false;
        }
        let (used_mib, budget_mib) = self.context.renderer().vram_usage_mib();
        // The reported usage may or may not include what was restored in this frame.
        let used_mib = used_mib.saturating_add(total.div_ceil(1024 * 1024));
        if self.headroom_deficit_bytes(used_mib, budget_mib, bytes) > 0 {
            return false;
        }
        self.direct_restores.bytes = total;
        true
    }

    /// Load `texture`, which a direct bindless array uses, again if only a placeholder is
    /// left of it and [`Self::take_direct_restore_budget`] allows it.
    pub(crate) fn restore_direct_placeholder(&mut self, texture: &Arc<Texture<R>>) -> bool {
        if !texture.is_evicted_placeholder() || texture.is_disposed() {
            return false;
        }
        let storage = texture.storage_texture();
        self.take_direct_restore_budget(storage.cache_accounting_size())
            && storage.restore_placeholder()
    }

    /// Keep the `textures` of a direct bindless array from being evicted as unused, and
    /// restore those that are only placeholders as far as the budget of this frame allows.
    ///
    /// Looks at all of them, so this should be called only once per frame and array.
    pub(crate) fn use_direct_array(&mut self, textures: &[(i32, Arc<Texture<R>>, i32)]) {
        let cur_frame = self.context.frame_number();
        for (_, texture, _) in textures {
            texture.touch_direct_bind_frame(cur_frame);
        }
        if !super::texture::has_evicted_placeholders()
            || !textures
                .iter()
                .any(|(_, texture, _)| texture.is_evicted_placeholder())
        {
            return;
        }
        // The memory of superseded textures belongs to newer ones, so that shaders are
        // less likely to sample them.
        for is_superseded in [false, true] {
            for (_, texture, _) in textures {
                if texture.is_evicted_placeholder()
                    && texture.is_marked_superseded() == is_superseded
                    // Otherwise it would only take up VRAM until it is evicted again.
                    && !self.is_dead_in_arrays(&texture.storage_texture())
                {
                    self.restore_direct_placeholder(texture);
                }
            }
        }
    }

    /// Settle or expire the lightweight 1-frame proactive demotion window.
    fn settle_proactive_demote(&mut self, cur_frame: u64, used_mib: u64) {
        if let Some(pf) = &mut self.proactive_demote_in_flight {
            if cur_frame.saturating_sub(pf.frame) > 1 {
                self.proactive_demote_in_flight = None;
                return;
            }
            let dropped = pf.used_mib.saturating_sub(used_mib) * 1024 * 1024;
            pf.bytes = pf.bytes.saturating_sub(dropped);
            pf.used_mib = used_mib;
            if pf.bytes == 0 {
                self.proactive_demote_in_flight = None;
            }
        }
    }

    /// Record bytes demoted to system RAM within the 1-frame proactive settle gate.
    fn note_proactive_demote(&mut self, cur_frame: u64, demoted: u64, used_mib: u64) {
        if demoted == 0 {
            return;
        }
        let pf = self
            .proactive_demote_in_flight
            .get_or_insert(ProactiveDemoteInFlight {
                frame: cur_frame,
                bytes: 0,
                used_mib,
            });
        pf.frame = cur_frame;
        pf.bytes = pf.bytes.saturating_add(demoted);
        let (after_mib, _) = self.context.renderer().vram_usage_mib();
        self.settle_proactive_demote(cur_frame, after_mib);
    }

    /// Whether host RAM and backend capabilities permit proactive VRAM -> system-RAM
    /// demotion (0-RAM `1x1x1` placeholder eviction never requires this).
    #[inline]
    fn can_use_sysram_demotion(&self, budget_mib: u64) -> bool {
        self.context.capabilities().supports_system_memory_textures
            && allow_proactive_sysram_demotion_for(self.host_ram_bytes, budget_mib)
    }

    /// Drops idle `TextureState::current_data` byte-comparison snapshots across
    /// cached textures (`>= 180` idle frames normally, or `>= 60` idle frames when
    /// global `current_data` bytes exceed the host cap).
    #[must_use]
    pub fn prune_idle_current_data(&self, cur_frame: u64) -> usize {
        const NORMAL_IDLE_FRAMES: u64 = 180;
        const OVER_CAP_IDLE_FRAMES: u64 = 60;
        let total_before = super::texture::current_data_total_bytes();
        if total_before == 0 {
            return 0;
        }
        let min_idle = if total_before > super::texture::current_data_global_cap_bytes() {
            OVER_CAP_IDLE_FRAMES
        } else {
            NORMAL_IDLE_FRAMES
        };
        let mut freed = 0usize;
        self.textures.for_each_overlap_range(0, u64::MAX, |cached| {
            if !cached.texture.is_disposed() {
                freed = freed.saturating_add(
                    cached
                        .texture
                        .release_current_data_if_idle(cur_frame, min_idle),
                );
            }
        });
        freed
    }

    /// How many bytes to move to system memory because the cache keeps more in VRAM than it
    /// should, which bound direct bindless arrays make it do. That is not worth it if less
    /// than `target_mib` of VRAM is used.
    fn cache_excess_bytes(&self, used_mib: u64, budget_mib: u64, target_mib: u64) -> u64 {
        let limit = self.cache.max_cache_memory_usage();
        if budget_mib < LARGE_DISCRETE_VRAM_MIN_BUDGET_MIB
            || used_mib <= target_mib
            || self.cache.total_size() <= limit
            || !self.can_use_sysram_demotion(budget_mib)
        {
            return 0;
        }
        // The size of the cache includes textures that are in system memory already.
        let resident: u64 = self
            .cache
            .iter()
            .map(|tex| tex.vram_accounting_size())
            .sum();
        resident
            .saturating_sub(limit)
            .min((used_mib - target_mib).saturating_mul(1024 * 1024))
    }

    /// Proactively reclaim cold `direct_bindless_pinned` textures at the frame
    /// boundary (called from `GpuContext::present()` while `TextureCache` is
    /// already locked and outside any active render pass).
    ///
    /// Keeps discrete GPUs (`> 4.5 GiB`) comfortably below driver VRAM paging
    /// cliffs (e.g. NVIDIA Pascal's `~9.5 GiB` cliff on 1080 Ti) by triggering at
    /// `> 68%` of budget and targeting `62%` with a lightweight 1-frame settle
    /// gate and `512 MiB` / `128` texture per-frame cap.
    ///
    /// Tier-0 superseded `db=1` textures (`age >= 8`) ALWAYS run via 0-RAM
    /// `1x1x1` placeholder eviction; Tier-1 cold RTs (`age >= 30`) ALSO run via
    /// 0-RAM placeholder eviction whenever system-RAM demotion is disallowed or
    /// out of headroom (e.g. 15.5 GiB RAM + 11 GiB VRAM).
    ///
    /// Below the trigger, cold textures only ever move to system memory, and only as far as
    /// `Self::cache_excess_bytes` asks for.
    pub fn proactive_frame_boundary_demote(&mut self) {
        super::texture::drain_retired_eviction_buffers(&self.context);
        let cur_frame = self.context.frame_number();
        self.evict_idle_sparse_reuse(cur_frame);
        if cur_frame != 0 && cur_frame % 60 == 0 && self.last_host_ram_trim_frame != cur_frame {
            self.last_host_ram_trim_frame = cur_frame;
            super::host_data_cache::trim_for_memory_pressure();
            let _ = self.prune_idle_current_data(cur_frame);
        }
        let (resident_mib, budget_mib) = self.context.renderer().vram_usage_mib();
        if budget_mib <= SMALL_HEADROOM_MAX_BUDGET_MIB {
            return;
        }
        let spilled = self.recent_spill_bytes();
        self.settle_proactive_demote(cur_frame, resident_mib);
        if self.last_proactive_demote_frame == cur_frame {
            return;
        }
        let effective_used_mib = self.effective_used_mib(resident_mib, budget_mib, 0);
        let spill_debt = self.spill_debt.map_or(0, |(_, debt)| debt);
        let (trigger_pct, target_pct) =
            proactive_demote_thresholds_pct(budget_mib, spilled, spill_debt);
        let trigger_mib = budget_mib * trigger_pct / 100;
        let target_mib = budget_mib * target_pct / 100;
        let demote_only = effective_used_mib <= trigger_mib;
        let scan = ExhaustedDemote {
            frame: cur_frame,
            used_mib: resident_mib,
            index_gen: self.rt_cache_gen,
            tight: is_significant_spill(spilled, spill_debt),
            demote_only,
        };
        if self
            .proactive_demote_exhausted
            .is_some_and(|exhausted| exhausted.covers(&scan))
        {
            return;
        }
        let raw_wanted = if demote_only {
            let midpoint_mib = u64::midpoint(trigger_mib, target_mib);
            self.cache_excess_bytes(effective_used_mib, budget_mib, midpoint_mib)
        } else {
            effective_used_mib
                .saturating_sub(target_mib)
                .saturating_mul(1024 * 1024)
        };
        let in_flight = self
            .proactive_demote_in_flight
            .map_or(0, |pf| pf.bytes)
            .max(super::texture::async_evict_in_flight_bytes());
        let wanted = raw_wanted.saturating_sub(in_flight);
        if wanted == 0 {
            return;
        }
        self.last_proactive_demote_frame = cur_frame;
        let (reclaimed, hit_batch_cap) = if demote_only {
            self.demote_cold_direct_bindless(wanted, cur_frame, EvictionCause::Headroom)
        } else {
            self.reclaim_cold_direct_bindless_with_caps(
                wanted,
                cur_frame,
                EvictionCause::Headroom,
                budget_mib,
                spilled,
                PROACTIVE_DEMOTE_MAX_BYTES_PER_FRAME,
                PROACTIVE_DEMOTE_MAX_COUNT_PER_FRAME,
                false,
                true,
                None,
            )
        };
        self.proactive_demote_exhausted = (reclaimed < wanted && !hit_batch_cap).then_some(scan);
        self.note_proactive_demote(cur_frame, reclaimed, resident_mib);
    }

    fn make_room_at(&mut self, now: Instant, upcoming_bytes: u64) {
        // Reclaim any retired async eviction staging buffers before sampling
        // live VRAM usage and spill telemetry.
        super::texture::drain_retired_eviction_buffers(&self.context);
        let renderer = self.context.renderer();
        let spilled = renderer.vram_spill_bytes();
        let (resident_mib, budget_mib) = renderer.vram_usage_mib();
        let used_mib = resident_mib + upcoming_bytes / (1024 * 1024);
        let spill_debt = self.update_spill_debt(now, spilled, budget_mib > 0);
        let recent_spill = self.recent_spill_bytes();
        self.settle_trims(resident_mib);
        let cur_frame = self.context.frame_number();
        self.settle_proactive_demote(cur_frame, resident_mib);

        let async_evict_bytes = super::texture::async_evict_in_flight_bytes();
        let async_evict_mib = async_evict_bytes / (1024 * 1024);
        let effective_used_mib = self.effective_used_mib(used_mib, budget_mib, upcoming_bytes);
        let deficit = vram_deficit_bytes(effective_used_mib, budget_mib);
        let level = if spill_debt > 0 {
            PressureLevel::Spilling
        } else if budget_mib > 0 && used_mib >= budget_mib {
            PressureLevel::Severe
        } else if deficit == 0 {
            PressureLevel::Reclaim
        } else if is_severe_pressure(
            effective_used_mib.saturating_sub(async_evict_mib),
            budget_mib,
        ) {
            PressureLevel::Severe
        } else {
            PressureLevel::Normal
        };
        let severe = level >= PressureLevel::Severe;
        self.direct_scan_last_evict_frame = cur_frame;
        self.direct_scan_vram_alloc_bytes_unseen = 0;
        self.direct_scan_last_pressure_critical = severe;
        // Small incremental spills wait for the full settle window so evicted
        // pooled textures can actually drop and report lower VRAM before firing
        // another trim, while severe pressure or large spill bursts react fast.
        let settle_time = if level == PressureLevel::Severe
            || (level == PressureLevel::Spilling && spill_debt > 16 * 1024 * 1024)
        {
            TRIM_SETTLE_TIME_SEVERE
        } else {
            TRIM_SETTLE_TIME
        };
        // Also without any pressure, as `track_sampled_texture` evicts before there is any.
        // Not because more spilled, though: textures are created much faster than evicted
        // ones are gone, and forgetting about those would evict as much again for each one
        // that spills. The debt makes room for them already.
        if self
            .trim_in_flight
            .is_some_and(|trim| now.saturating_duration_since(trim.start) >= settle_time)
        {
            self.trim_in_flight = None;
        }
        // Spilled textures stay in system RAM for as long as they live, so cap
        // per-trim spill evictions to `max(spill_debt, min(deficit, 64 MiB))`
        // regardless of cumulative live spill bytes instead of nuking the full
        // 200+ MiB deficit on every tiny incremental spill.
        let wanted = if level == PressureLevel::Reclaim {
            spilled
        } else if level == PressureLevel::Spilling {
            spill_debt.max(deficit.min(64 * 1024 * 1024))
        } else {
            deficit
        };
        // The debt only counts what was not made room for yet. Include async
        // eviction bytes already queued by `AutoDeleteCache` and any 1-frame
        // proactive demotion in flight so pending retirements do not trigger
        // redundant mid-frame storms.
        let proactive_in_flight = self.proactive_demote_in_flight.map_or(0, |pf| pf.bytes);
        let in_flight = self
            .trim_in_flight
            .map_or(0, |trim| trim.bytes)
            .max(async_evict_bytes)
            .max(proactive_in_flight);
        let wanted = wanted.saturating_sub(in_flight).max(spill_debt);
        let retry_frames = if severe {
            TRIM_RETRY_FRAMES_SEVERE
        } else {
            TRIM_RETRY_FRAMES
        };
        let (midframe_trigger_pct, midframe_target_pct) =
            midframe_demote_thresholds_pct(budget_mib, recent_spill, spill_debt);
        if wanted == 0 {
            // Mid-frame emergency reclaim fallback when a single-frame spike
            // pushes a discrete GPU above its mid-frame demote threshold before
            // the next `present()`. Never let a tiny stale spill (`< 64 MiB`
            // with `spill_debt == 0`) bypass `MIDFRAME_PH_MAX_PASSES_PER_FRAME`.
            let uncounted_mib = effective_used_mib.saturating_sub(in_flight / (1024 * 1024));
            let emergency = is_significant_spill(recent_spill, spill_debt)
                || (budget_mib > 0 && used_mib >= budget_mib);
            if self.midframe_ph_passes_frame != cur_frame {
                self.midframe_ph_passes_frame = cur_frame;
                self.midframe_ph_passes_count = 0;
            }
            if budget_mib > SMALL_HEADROOM_MAX_BUDGET_MIB
                && uncounted_mib > budget_mib * midframe_trigger_pct / 100
                && (emergency || self.midframe_ph_passes_count < MIDFRAME_PH_MAX_PASSES_PER_FRAME)
                && !self.trim_exhausted.is_some_and(|(frame, exhausted)| {
                    cur_frame.saturating_sub(frame) < TRIM_RETRY_FRAMES
                        && PressureLevel::Normal <= exhausted
                })
            {
                let target_mib = budget_mib * midframe_target_pct / 100;
                let midframe_wanted = uncounted_mib
                    .saturating_sub(target_mib)
                    .saturating_mul(1024 * 1024);
                if midframe_wanted > 0 {
                    self.midframe_ph_passes_count = self.midframe_ph_passes_count.saturating_add(1);
                    let (reclaimed, hit_batch_cap) = self.reclaim_cold_direct_bindless_with_caps(
                        midframe_wanted,
                        cur_frame,
                        EvictionCause::Headroom,
                        budget_mib,
                        recent_spill,
                        DEMOTE_MAX_BYTES_PER_TRIM,
                        DEMOTE_MAX_COUNT_PER_TRIM,
                        false,
                        false,
                        None,
                    );
                    self.trim_exhausted = (reclaimed < midframe_wanted && !hit_batch_cap)
                        .then_some((cur_frame, PressureLevel::Normal));
                    if reclaimed > 0 {
                        self.note_proactive_demote(cur_frame, reclaimed, resident_mib);
                        self.note_trim(now, reclaimed, resident_mib);
                    }
                }
            }
            return;
        }
        if !self.sparse_reuse.is_empty() {
            self.evict_sparse_reuse_for_pressure(if severe { usize::MAX } else { 4 });
        }
        if self.trim_exhausted.is_some_and(|(frame, exhausted)| {
            cur_frame.saturating_sub(frame) < retry_frames && level <= exhausted
        }) {
            return;
        }

        let cause = match level {
            PressureLevel::Reclaim => EvictionCause::Reclaim,
            PressureLevel::Normal => EvictionCause::Headroom,
            PressureLevel::Severe => EvictionCause::Severe,
            PressureLevel::Spilling => EvictionCause::Spill,
        };
        let clean_first = cause == EvictionCause::Headroom
            || (cause == EvictionCause::Severe && budget_mib > 0 && used_mib < budget_mib);
        let allow_midframe_demote =
            budget_mib == 0 || effective_used_mib > budget_mib * midframe_trigger_pct / 100;
        let (freed, hit_batch_cap) = self.trim_cold_textures_inner(
            wanted,
            cur_frame,
            level.limits_for(budget_mib, recent_spill, spill_debt),
            cause,
            clean_first,
            allow_midframe_demote,
        );
        self.trim_exhausted = (freed < wanted && !hit_batch_cap).then_some((cur_frame, level));
        if let Some((_, debt)) = &mut self.spill_debt {
            *debt = debt.saturating_sub(freed);
        }
        self.note_trim(now, freed, resident_mib);
    }

    /// Remember that `freed` bytes were evicted since the reported usage was `used_mib`.
    fn note_trim(&mut self, now: Instant, freed: u64, used_mib: u64) {
        if freed == 0 {
            return;
        }
        let trim = self.trim_in_flight.get_or_insert(TrimInFlight {
            start: now,
            bytes: 0,
            used_mib,
        });
        trim.bytes = trim.bytes.saturating_add(freed);
        // The memory of textures that were disposed right away may be free already.
        let (used_mib, _) = self.context.renderer().vram_usage_mib();
        self.settle_trims(used_mib);
    }

    /// Forget evictions as soon as the reported usage, now `used_mib`, drops by as much.
    ///
    /// Subtracting them from it once more would hide just as much of what is loaded
    /// next, and a new scene fills VRAM up again well within [`TRIM_SETTLE_TIME`].
    ///
    /// Drops count from the last reported usage, not from the lowest one: while textures
    /// keep being loaded, it may never get that low again although all evicted ones are
    /// gone, and counting them until the trim times out would hold back the next one.
    fn settle_trims(&mut self, used_mib: u64) {
        if let Some(trim) = &mut self.trim_in_flight {
            let dropped = trim.used_mib.saturating_sub(used_mib) * 1024 * 1024;
            trim.bytes = trim.bytes.saturating_sub(dropped);
            trim.used_mib = used_mib;
            if trim.bytes == 0 {
                self.trim_in_flight = None;
            }
        }
    }

    /// Free up to `wanted` bytes of textures that were not used for as long as
    /// the first of the `limits` says, then the next one if that is not enough.
    /// Only so many of them are read back, however many `limits` there are, and none for
    /// [`EvictionCause::Headroom`] as long as dropping others is enough: there still is
    /// VRAM left, which is no reason to wait for the GPU.
    /// Returns the bytes that will become free.
    fn trim_cold_textures(
        &mut self,
        wanted: u64,
        cur_frame: u64,
        limits: &[IdleLimits],
        cause: EvictionCause,
        clean_first: bool,
    ) -> u64 {
        self.trim_cold_textures_inner(wanted, cur_frame, limits, cause, clean_first, true)
            .0
    }

    fn trim_cold_textures_inner(
        &mut self,
        wanted: u64,
        cur_frame: u64,
        limits: &[IdleLimits],
        cause: EvictionCause,
        clean_first: bool,
        allow_demote: bool,
    ) -> (u64, bool) {
        let start = Instant::now();
        self.adopt_orphans();
        self.purge_untracked_entries();
        let pooled: Vec<_> = self
            .sampler_lru
            .iter()
            .filter_map(|(weak, _)| weak.upgrade())
            .collect();

        // Staging textures hold no content between uses, so they go first.
        let mut freed = 0u64;
        let staging_idle = limits.iter().map(|limits| limits.render_target).min();
        for texture in self.cache.iter().chain(&pooled) {
            freed = freed.saturating_add(
                texture.release_idle_staging(cur_frame, staging_idle.unwrap_or(u64::MAX)),
            );
        }
        if freed >= wanted {
            return (freed, false);
        }
        let policy = match cause {
            EvictionCause::Headroom => EvictionPolicy::HEADROOM,
            EvictionCause::Severe => EvictionPolicy::SEVERE,
            EvictionCause::Spill => EvictionPolicy::SPILL,
            EvictionCause::SamplerBudget | EvictionCause::Reclaim => EvictionPolicy::STANDARD,
        };
        let (cold, bytes) = select_coldest_with_policy(
            self.cache.iter().chain(&pooled),
            wanted - freed,
            cur_frame,
            limits,
            clean_first,
            policy,
            |tex| self.superseded_state(tex) == Superseded::Fully,
        );
        EvictionStep::Scan.finish(start);
        self.evict_selected(&cold, cur_frame, cause);
        freed = freed.saturating_add(bytes);
        let mut hit_batch_cap = false;
        if allow_demote
            && freed < wanted
            && matches!(
                cause,
                EvictionCause::Headroom | EvictionCause::Severe | EvictionCause::Spill
            )
        {
            let (_, budget_mib) = self.context.renderer().vram_usage_mib();
            let spilled = self.recent_spill_bytes();
            let (reclaimed, cap_hit) = self.reclaim_cold_direct_bindless_with_caps(
                wanted - freed,
                cur_frame,
                cause,
                budget_mib,
                spilled,
                DEMOTE_MAX_BYTES_PER_TRIM,
                DEMOTE_MAX_COUNT_PER_TRIM,
                true,
                false,
                Some(&pooled),
            );
            freed = freed.saturating_add(reclaimed);
            hit_batch_cap = cap_hit;
        }
        (freed, hit_batch_cap)
    }

    /// Unified in-place `db=1` VRAM reclamation:
    /// 1. Tier-0 superseded `db=1` textures (`age >= 8`) ALWAYS stub to a `1x1x1`
    ///    placeholder (`0` VRAM + `0` extra host RAM).
    /// 2. When system-RAM demotion is disallowed/unavailable (e.g. 15.5 GiB RAM +
    ///    11 GiB VRAM 1080 Ti), Tier-1 cold RTs (`age >= 90/30/24/16`) ALSO stub
    ///    to a `1x1x1` placeholder (`0` extra host RAM).
    /// 3. Otherwise, Tier-1/2/3 run through `demote_cold_direct_bindless_with_caps`
    ///    (falling back to Tier-1 placeholder eviction if OS RAM headroom runs dry).
    ///
    /// Shares one upgraded `pooled` snapshot across all internal passes (and reuses
    /// the caller's snapshot when `pooled_opt` is `Some`).
    #[allow(clippy::too_many_arguments)]
    fn reclaim_cold_direct_bindless_with_caps(
        &mut self,
        wanted: u64,
        cur_frame: u64,
        cause: EvictionCause,
        budget_mib: u64,
        spilled_bytes: u64,
        max_bytes: u64,
        max_count: usize,
        allow_spill_sysram_fallback: bool,
        allow_sync_gpu_flush: bool,
        pooled_opt: Option<&[Arc<Texture<R>>]>,
    ) -> (u64, bool) {
        if wanted == 0 {
            return (0, false);
        }
        let owned_pooled: Vec<Arc<Texture<R>>>;
        let pooled: &[Arc<Texture<R>>] = if let Some(existing) = pooled_opt {
            existing
        } else {
            self.adopt_orphans();
            self.purge_untracked_entries();
            owned_pooled = self
                .sampler_lru
                .iter()
                .filter_map(|(weak, _)| weak.upgrade())
                .collect();
            &owned_pooled
        };

        let can_sysram = self.can_use_sysram_demotion(budget_mib);
        let (mut freed, mut hit_batch_cap) = self
            .evict_cold_direct_bindless_to_placeholder_with_caps(
                wanted,
                cur_frame,
                cause,
                budget_mib,
                spilled_bytes,
                max_bytes,
                max_count,
                !can_sysram,
                allow_sync_gpu_flush,
                pooled,
            );
        if freed >= wanted || hit_batch_cap {
            if freed > 0 {
                self.purge_untracked_entries();
            }
            return (freed, hit_batch_cap);
        }
        if can_sysram {
            let rem_bytes_cap = max_bytes.saturating_sub(freed);
            if rem_bytes_cap > 0 {
                let (demoted, sysram_cap_hit) = self.demote_cold_direct_bindless_with_caps(
                    wanted - freed,
                    cur_frame,
                    cause,
                    budget_mib,
                    spilled_bytes,
                    rem_bytes_cap,
                    max_count,
                    pooled,
                );
                freed = freed.saturating_add(demoted);
                hit_batch_cap |= sysram_cap_hit;
                // If sysram headroom ran dry while still above target, fall back
                // to Tier-1 cold RT 0-RAM placeholder eviction.
                if freed < wanted && !hit_batch_cap {
                    let rem_cap2 = max_bytes.saturating_sub(freed);
                    if rem_cap2 > 0 {
                        let (ph_fb, ph_fb_cap) = self
                            .evict_cold_direct_bindless_to_placeholder_with_caps(
                                wanted - freed,
                                cur_frame,
                                cause,
                                budget_mib,
                                spilled_bytes,
                                rem_cap2,
                                max_count,
                                true,
                                allow_sync_gpu_flush,
                                pooled,
                            );
                        freed = freed.saturating_add(ph_fb);
                        hit_batch_cap |= ph_fb_cap;
                    }
                }
            }
        } else if allow_spill_sysram_fallback
            && cause == EvictionCause::Spill
            && self.context.capabilities().supports_system_memory_textures
        {
            let rem_bytes_cap = max_bytes.saturating_sub(freed);
            if rem_bytes_cap > 0 {
                let (demoted, sysram_cap_hit) = self.demote_cold_direct_bindless_with_caps(
                    wanted - freed,
                    cur_frame,
                    cause,
                    budget_mib,
                    spilled_bytes,
                    rem_bytes_cap,
                    max_count,
                    pooled,
                );
                freed = freed.saturating_add(demoted);
                hit_batch_cap |= sysram_cap_hit;
            }
        }
        if freed > 0 {
            self.purge_untracked_entries();
        }
        (freed, hit_batch_cap)
    }

    /// In-place `1x1x1` placeholder eviction (`0` VRAM + `0` extra host RAM) for
    /// superseded `db=1` textures (Tier 0, `age >= 8`) and optionally cold
    /// depth/float or non-sampler-owned `db=1` RTs (Tier 1).
    ///
    /// Never gated on `allow_proactive_sysram_demotion_for`,
    /// `sysram_demotion_headroom_bytes`, or `supports_system_memory_textures`.
    #[allow(clippy::too_many_arguments)]
    fn evict_cold_direct_bindless_to_placeholder_with_caps(
        &self,
        wanted: u64,
        cur_frame: u64,
        cause: EvictionCause,
        budget_mib: u64,
        spilled_bytes: u64,
        max_bytes: u64,
        max_count: usize,
        include_tier1_cold_rts: bool,
        allow_sync_gpu_flush: bool,
        pooled: &[Arc<Texture<R>>],
    ) -> (u64, bool) {
        if wanted == 0 {
            return (0, false);
        }
        let spill_debt = self.spill_debt.map_or(0, |(_, debt)| debt);
        let rt_min_age = demote_rt_idle_frames(cause, budget_mib, spilled_bytes, spill_debt);
        let reclaim_target = wanted.min(max_bytes);
        // Arrays sample nothing but black from a placeholder, so protect bound direct
        // arrays during routine `Headroom` trims, except for what is dead for certain
        // (`is_dead_in_arrays`) — but under `Severe` or `Spill`
        // pressure ANY GPU (including 8–12 GiB cards running 4K Switch 2 titles)
        // must be able to reclaim cold/superseded entries before VRAM exhausts and
        // spills active render targets to system RAM.
        let is_emergency = matches!(cause, EvictionCause::Severe | EvictionCause::Spill);

        // What newer textures own only in part has to be read back. Mid-frame, that is
        // only worth it if the alternative is to run out of VRAM.
        let allow_partial_flush = allow_sync_gpu_flush
            || (cause == EvictionCause::Spill && budget_mib <= SMALL_HEADROOM_MAX_BUDGET_MIB);

        // Priority tier: Tier 0 superseded first (discard_contents = true unless
        // it is only `Superseded::Mostly`), then Tier 1 cold RTs (flush if needed,
        // discard_contents = false).
        //
        // Phase 1 collects zero-stall Tier-0 (`is_marked_superseded()`) and
        // clean non-GPU-modified Tier-1 candidates without running expensive
        // `superseded_state` range overlap queries. Phase 2 only invokes
        // `superseded_state` if Phase 1 did not already
        // satisfy `reclaim_target`, and during mid-frame trims
        // (`!allow_sync_gpu_flush`) skips non-superseded GPU-modified Tier-1
        // RTs so GPU readback flushes defer cleanly to `present()`.
        let mut candidates: Vec<(
            (u8, std::cmp::Reverse<u64>),
            Superseded,
            u64,
            Arc<Texture<R>>,
        )> = Vec::new();
        let mut deferred: Vec<(u64, u64, bool, bool, &Arc<Texture<R>>)> = Vec::new();
        let mut fast_reclaim_bytes = 0u64;
        for tex in self.cache.iter().chain(pooled) {
            if tex.is_view()
                || tex.is_disposed()
                || tex.is_in_system_memory()
                || tex.is_evicted_placeholder()
                || tex.is_buffer_texture()
                || tex.is_sparse_virtual()
                || tex.is_actively_bound()
            {
                continue;
            }
            let vram_bytes = tex.vram_accounting_size();
            if vram_bytes < DEMOTE_MIN_BYTES {
                continue;
            }
            let mut age = idle_frames(tex, cur_frame, is_emergency);
            let needs_proof = age < PLACEHOLDER_SUPERSEDED_IDLE_FRAMES;
            if needs_proof {
                age = idle_frames(tex, cur_frame, true);
                if age < PLACEHOLDER_SUPERSEDED_IDLE_FRAMES {
                    continue;
                }
            }
            let is_db = tex.is_direct_bindless_pinned();
            let can_be_tier0 = is_db || tex.cache_node().is_none();
            if !can_be_tier0 {
                continue;
            }
            if tex.is_marked_superseded() {
                if needs_proof && !self.is_dead_in_arrays(tex) {
                    continue;
                }
                let score = vram_bytes.saturating_mul(age);
                candidates.push((
                    (0u8, std::cmp::Reverse(score)),
                    Superseded::Fully,
                    vram_bytes,
                    Arc::clone(tex),
                ));
                fast_reclaim_bytes = fast_reclaim_bytes.saturating_add(vram_bytes);
                continue;
            }
            let is_tier1_rt = include_tier1_cold_rts
                && !needs_proof
                && is_db
                && age >= rt_min_age
                && (!tex.is_sampler_owned()
                    || is_depth_or_float_rt_format(tex.info().format_info.format));
            if is_tier1_rt && !tex.is_gpu_modified() {
                let score = vram_bytes.saturating_mul(age);
                candidates.push((
                    (1u8, std::cmp::Reverse(score)),
                    Superseded::No,
                    vram_bytes,
                    Arc::clone(tex),
                ));
                fast_reclaim_bytes = fast_reclaim_bytes.saturating_add(vram_bytes);
                continue;
            }
            deferred.push((vram_bytes, age, is_tier1_rt, needs_proof, tex));
        }
        if fast_reclaim_bytes < reclaim_target {
            for (vram_bytes, age, is_tier1_rt, needs_proof, tex) in deferred {
                let superseded = if !needs_proof {
                    self.superseded_state(tex)
                } else if self.is_dead_in_arrays(tex) {
                    Superseded::Fully
                } else {
                    continue;
                };
                let tier = match superseded {
                    Superseded::Fully => 0u8,
                    Superseded::Mostly if allow_partial_flush || !tex.is_gpu_modified() => 0u8,
                    _ if is_tier1_rt && allow_sync_gpu_flush => 1u8,
                    _ => continue,
                };
                let score = vram_bytes.saturating_mul(age);
                candidates.push((
                    (tier, std::cmp::Reverse(score)),
                    superseded,
                    vram_bytes,
                    Arc::clone(tex),
                ));
                fast_reclaim_bytes = fast_reclaim_bytes.saturating_add(vram_bytes);
                if fast_reclaim_bytes >= reclaim_target {
                    break;
                }
            }
        }
        candidates.sort_unstable_by_key(|&(order, _, _, _)| order);

        let mut evicted_bytes = 0u64;
        let mut evicted_count = 0usize;
        let mut hit_batch_cap = false;
        for (_, superseded, vram_bytes, tex) in candidates {
            if evicted_bytes >= wanted {
                break;
            }
            if evicted_count >= max_count || (evicted_count > 0 && evicted_bytes >= max_bytes) {
                hit_batch_cap = true;
                break;
            }
            if evicted_count > 0 && evicted_bytes.saturating_add(vram_bytes) > max_bytes {
                hit_batch_cap = true;
                continue;
            }
            // What bound arrays may still need can be loaded from guest memory again, unless
            // it would have to be written there first.
            let discard = superseded == Superseded::Fully
                && (tex.is_gpu_modified()
                    || tex.has_deferred_copies()
                    || self.may_discard(&tex, cur_frame));
            if !discard {
                self.note_newer_textures(&tex);
            }
            let freed = tex.evict_to_placeholder_with_policy(
                discard,
                allow_sync_gpu_flush || superseded == Superseded::Mostly,
            );
            if freed > 0 {
                evicted_bytes = evicted_bytes.saturating_add(freed);
                evicted_count += 1;
                ANY_TEXTURE_EVICTION.store(true, AtomicOrdering::Release);
                EVICTED_PLACEHOLDER.0.fetch_add(1, AtomicOrdering::Relaxed);
                EVICTED_PLACEHOLDER
                    .1
                    .fetch_add(freed, AtomicOrdering::Relaxed);
            }
        }
        (evicted_bytes, hit_batch_cap)
    }

    /// Layer-2 in-place VRAM pressure relief: migrates cold `direct_bindless_pinned`
    /// textures from `DEVICE_LOCAL` VRAM into GPU-accessible system memory without
    /// disposing them or removing them from `TexturePool` slots (zero
    /// `scan_populated_direct_ref_presynced` reload storm).
    ///
    /// Returns `(demoted_bytes, hit_batch_cap)`.
    fn demote_cold_direct_bindless(
        &mut self,
        wanted: u64,
        cur_frame: u64,
        cause: EvictionCause,
    ) -> (u64, bool) {
        let (_, budget_mib) = self.context.renderer().vram_usage_mib();
        let spilled = self.recent_spill_bytes();
        self.adopt_orphans();
        self.purge_untracked_entries();
        let pooled: Vec<_> = self
            .sampler_lru
            .iter()
            .filter_map(|(weak, _)| weak.upgrade())
            .collect();
        let (demoted, hit_cap) = self.demote_cold_direct_bindless_with_caps(
            wanted,
            cur_frame,
            cause,
            budget_mib,
            spilled,
            DEMOTE_MAX_BYTES_PER_TRIM,
            DEMOTE_MAX_COUNT_PER_TRIM,
            &pooled,
        );
        if demoted > 0 {
            self.purge_untracked_entries();
        }
        (demoted, hit_cap)
    }

    #[allow(clippy::too_many_arguments)]
    fn demote_cold_direct_bindless_with_caps(
        &self,
        wanted: u64,
        cur_frame: u64,
        cause: EvictionCause,
        budget_mib: u64,
        spilled_bytes: u64,
        max_bytes: u64,
        max_count: usize,
        pooled: &[Arc<Texture<R>>],
    ) -> (u64, bool) {
        if wanted == 0 || !self.context.capabilities().supports_system_memory_textures {
            return (0, false);
        }
        let spill_debt = self.spill_debt.map_or(0, |(_, debt)| debt);
        let rt_min_age = demote_rt_idle_frames(cause, budget_mib, spilled_bytes, spill_debt);
        let (sampled_min_age, astc_min_age) = match cause {
            EvictionCause::Headroom | EvictionCause::SamplerBudget => {
                (DEMOTE_SAMPLED_IDLE_PROACTIVE, DEMOTE_ASTC_IDLE_PROACTIVE)
            }
            EvictionCause::Severe => (DEMOTE_SAMPLED_IDLE_SEVERE, DEMOTE_ASTC_IDLE_SEVERE),
            EvictionCause::Spill => (DEMOTE_SAMPLED_IDLE_SPILL, DEMOTE_ASTC_IDLE_SPILL),
            EvictionCause::Reclaim => return (0, false),
        };
        // Arrays sample the exact same real pixels from system memory (never black
        // placeholders), only slower — so proactive `Headroom` demotion above the
        // 72% VRAM trigger must be allowed to migrate cold bindless textures by
        // `last_used_frame` before active 4K render targets ever hit VRAM spill.
        let is_emergency = true;

        // Priority tier: superseded first (0), then RTs (1), non-ASTC sampled (2), ASTC (3).
        let mut live_sysram_bytes = 0u64;
        let mut candidates: Vec<(
            (u8, std::cmp::Reverse<u64>),
            Superseded,
            u64,
            u64,
            Arc<Texture<R>>,
        )> = Vec::new();
        for tex in self.cache.iter().chain(pooled) {
            if tex.is_view() || tex.is_disposed() {
                continue;
            }
            if tex.is_in_system_memory() {
                live_sysram_bytes = live_sysram_bytes.saturating_add(tex.cache_accounting_size());
                continue;
            }
            if tex.is_evicted_placeholder()
                || tex.is_buffer_texture()
                || tex.is_sparse_virtual()
                || tex.is_actively_bound()
                || !tex.is_direct_bindless_pinned()
            {
                continue;
            }
            let vram_bytes = tex.vram_accounting_size();
            if vram_bytes < DEMOTE_MIN_BYTES {
                continue;
            }
            let age = idle_frames(tex, cur_frame, is_emergency);
            // Gate by minimum superseded idle age BEFORE scanning physical range
            // overlaps so active current-frame textures skip range queries.
            if age < DEMOTE_SUPERSEDED_IDLE_FRAMES {
                continue;
            }
            let superseded = self.superseded_state(tex);
            let is_rt = !tex.is_sampler_owned()
                || is_depth_or_float_rt_format(tex.info().format_info.format);
            let is_astc = tex.is_astc();
            let min_age = if superseded != Superseded::No {
                DEMOTE_SUPERSEDED_IDLE_FRAMES
            } else if is_rt {
                rt_min_age
            } else if !is_astc {
                sampled_min_age
            } else {
                astc_min_age
            };
            if age < min_age {
                continue;
            }
            let tier = if superseded != Superseded::No {
                0
            } else if is_rt {
                1
            } else if !is_astc {
                2
            } else {
                3
            };
            let score = vram_bytes.saturating_mul(age);
            candidates.push((
                (tier, std::cmp::Reverse(score)),
                superseded,
                age,
                vram_bytes,
                Arc::clone(tex),
            ));
        }
        let sysram_headroom = sysram_demotion_headroom_bytes(
            self.host_ram_bytes,
            ryujinx_common::system_interop::available_physical_memory_bytes(),
            ryujinx_common::system_interop::process_resident_memory_mib(),
            live_sysram_bytes,
        );
        let wanted = wanted.min(sysram_headroom);
        if wanted == 0 {
            return (0, false);
        }
        candidates.sort_unstable_by_key(|&(order, _, _, _, _)| order);

        let mut demoted_bytes = 0u64;
        let mut demoted_count = 0usize;
        let mut hit_batch_cap = false;
        for (_, superseded, age, vram_bytes, tex) in candidates {
            if demoted_bytes >= wanted {
                break;
            }
            if demoted_count >= max_count || (demoted_count > 0 && demoted_bytes >= max_bytes) {
                hit_batch_cap = true;
                break;
            }
            if demoted_count > 0 && demoted_bytes.saturating_add(vram_bytes) > max_bytes {
                hit_batch_cap = true;
                continue;
            }
            // Never downscale live pooled textures: re-binding them would trigger
            // `ensure_vram_resident` followed by a `scale_mismatch` reallocation.
            let discard = superseded == Superseded::Fully && self.may_discard(&tex, cur_frame);
            let downscale_to_1x = discard
                && age >= DEMOTE_DOWNSCALE_MIN_IDLE_FRAMES
                && !tex.has_live_pool_owner_in_family();
            let freed = tex.demote_to_system_memory(discard, downscale_to_1x);
            if freed > 0 {
                demoted_bytes = demoted_bytes.saturating_add(freed);
                demoted_count += 1;
                ANY_TEXTURE_EVICTION.store(true, AtomicOrdering::Release);
                DEMOTED_SYSRAM.0.fetch_add(1, AtomicOrdering::Relaxed);
                DEMOTED_SYSRAM.1.fetch_add(freed, AtomicOrdering::Relaxed);
            }
        }
        (demoted_bytes, hit_batch_cap)
    }

    /// Calls `f` with each live storage texture that shares guest memory with `texture` and
    /// was modified by the GPU after the sequence number `newer_than`, until `f` returns
    /// `true`.
    fn for_each_newer_overlap(
        &self,
        texture: &Texture<R>,
        range: &MultiRange,
        newer_than: i64,
        mut f: impl FnMut(&Texture<R>) -> bool,
    ) {
        let tex_uid = texture.uid();
        let tex_last_used = texture.last_used_frame();
        let mut done = false;
        let mut seen_uids = self.superseded_scratch.lock();
        seen_uids.clear();
        self.textures.for_each_overlap_multi(range, |cached| {
            if done {
                return;
            }
            let other = &cached.texture;
            let other_uid = other.uid();
            if other_uid == tex_uid
                || other.is_disposed()
                || other.is_buffer_texture()
                || other.is_view()
                || !other.host_texture_present()
                || other.is_evicted_placeholder()
            {
                return;
            }
            let other_frame = other.last_used_frame();
            if other_frame < tex_last_used
                || !other.is_gpu_modified()
                || other.modified_sequence() <= newer_than
            {
                return;
            }
            if seen_uids.contains(&other_uid) {
                return;
            }
            seen_uids.push(other_uid);
            done = f(other);
        });
    }

    /// Make sure that reading `texture` back does not replace the data of newer textures
    /// in guest memory, in case they are written back first.
    fn note_newer_textures(&self, texture: &Texture<R>) {
        if texture.is_gpu_modified() {
            let newer_than = texture.modified_sequence();
            self.for_each_newer_overlap(texture, &texture.range(), newer_than, |other| {
                texture.note_overwritten(&other.range())
            });
        }
    }

    /// Whether the data of `texture` is of no use anymore if newer textures own all of its
    /// guest memory.
    fn may_discard(&self, texture: &Texture<R>, cur_frame: u64) -> bool {
        !is_reachable(texture, cur_frame) || self.is_dead_in_arrays(texture)
    }

    /// Whether nothing that samples `texture` through a bound direct bindless array can
    /// expect its data, because all of its guest memory was written for other textures.
    ///
    /// This is stricter than [`Self::superseded_state`]. The guest may have loaded
    /// something else there since, or still share the data with others, and textures that
    /// were only created to read the same memory prove nothing.
    fn is_dead_in_arrays(&self, texture: &Texture<R>) -> bool {
        if texture.is_view()
            || texture.is_actively_bound()
            || texture.has_deferred_copies()
            || texture.has_copy_links_fast()
        {
            return false;
        }
        if texture.is_marked_superseded() && !texture.has_tracking_dirty_fast() {
            return true;
        }
        let range = texture.range();
        if !is_mapped(&range) {
            return false;
        }
        let newer_than = texture.modified_sequence().max(texture.loaded_sequence());
        let mut newer = AddressRanges::default();
        let mut covered = false;
        self.for_each_newer_overlap(texture, &range, newer_than, |other| {
            // It is dirty too if the guest wrote there, unlike if `texture` only has to load
            // its data again.
            if !other.has_tracking_dirty_fast() {
                newer.add_overlap(&range, &other.range());
                covered = newer.cover(&range);
            }
            covered
        });
        covered
    }

    /// Returns how much of `texture`'s old VRAM contents are provably superseded:
    /// - `Fully` if it was explicitly marked superseded by an incompatible non-active
    ///   overlap, or strictly newer GPU-modified live non-view textures cover 100% of
    ///   its physical range together.
    /// - `Mostly` if they cover `>= 50%` of it and it is a depth/float or
    ///   non-sampler-owned RT (`!is_sampler_owned() || is_depth_or_float_rt_format`).
    fn superseded_state(&self, texture: &Texture<R>) -> Superseded {
        if texture.is_view() {
            return Superseded::No;
        }
        if texture.is_marked_superseded() && !texture.is_actively_bound() {
            return Superseded::Fully;
        }
        let range = texture.range();
        if !is_mapped(&range) {
            return Superseded::No;
        }
        let mut newer: AddressRanges = texture.overwritten_ranges();
        let mut covered = newer.cover(&range);
        if !covered {
            self.for_each_newer_overlap(texture, &range, texture.modified_sequence(), |other| {
                newer.add_overlap(&range, &other.range());
                covered = newer.cover(&range);
                covered
            });
        }
        let is_rt_candidate = !texture.is_sampler_owned()
            || is_depth_or_float_rt_format(texture.info().format_info.format);
        if covered {
            Superseded::Fully
        } else if is_rt_candidate && newer.total_size().saturating_mul(2) >= range.total_size() {
            Superseded::Mostly
        } else {
            Superseded::No
        }
    }

    /// Evict textures chosen by [`select_coldest_with_policy`].
    fn evict_selected(
        &mut self,
        selected: &[Arc<Texture<R>>],
        cur_frame: u64,
        cause: EvictionCause,
    ) {
        super::texture::drain_retired_eviction_buffers(&self.context);
        let _flush_src =
            super::texture::FlushSourceScope::enter(super::texture::FlushSource::VramEvict);
        // Snapshot superseded flags BEFORE evicting any texture in `selected` so
        // evicting a larger newer texture earlier in the batch cannot cause a
        // smaller superseded texture later in the same batch to read back stale
        // data over the newer texture's freshly flushed guest memory.
        let superseded_flags: Vec<bool> = selected
            .iter()
            .map(|texture| {
                if !texture.is_gpu_modified() {
                    return false;
                }
                let superseded = self.superseded_state(texture) == Superseded::Fully;
                if !superseded {
                    self.note_newer_textures(texture);
                }
                superseded
            })
            .collect();
        for (texture, superseded) in selected.iter().zip(superseded_flags) {
            let reloads = texture.eviction_reloads();
            self.evictions
                .note_eviction(&texture.range(), reloads, cur_frame);
            ANY_TEXTURE_EVICTION.store(true, AtomicOrdering::Release);
            let (count, bytes) = &EVICTIONS[cause as usize];
            count.fetch_add(1, AtomicOrdering::Relaxed);
            bytes.fetch_add(texture.cache_accounting_size(), AtomicOrdering::Relaxed);
            let step = if texture.is_gpu_modified() && !superseded {
                READ_BACK_BYTES.fetch_add(texture.cache_accounting_size(), AtomicOrdering::Relaxed);
                EvictionStep::ReadBack
            } else {
                EvictionStep::Drop
            };
            let start = Instant::now();
            let disposed = if superseded {
                self.cache.evict_family_superseded(texture)
            } else {
                self.cache.evict_family(texture)
            };
            for tex in disposed {
                self.remove_texture_from_cache(&tex);
            }
            if superseded {
                let _ = self.remove_texture_from_cache(texture);
            }
            step.finish(start);
            if !texture.is_disposed() {
                // Its pools drop it on their next use. Until then it must not be
                // picked again, and it stays tracked in case one of them still
                // finds it in the index and keeps using it.
                texture.touch_used_frame(cur_frame);
                self.track_pooled(texture);
            }
        }
        self.purge_untracked_entries();
    }

    /// Add a texture that is alive without being in `cache` to `sampler_lru`.
    fn track_pooled(&mut self, texture: &Arc<Texture<R>>) {
        let cache_bytes = texture.cache_accounting_size();
        if cache_bytes < 64 * 1024 || texture.set_pressure_tracked(true) {
            return;
        }
        let vram_bytes = texture.vram_accounting_size();
        self.sampler_lru
            .push_back((Arc::downgrade(texture), vram_bytes));
        self.sampler_lru_bytes = self.sampler_lru_bytes.saturating_add(vram_bytes);
    }

    /// Keep track of textures that left `cache` while a texture pool or a view still
    /// refers to them. Descriptors of old render targets often stay in the pool for
    /// the whole session, and nothing else would ever free their VRAM.
    fn adopt_orphans(&mut self) {
        for texture in self.cache.take_orphans() {
            if !texture.is_disposed() && texture.cache_node().is_none() {
                self.track_pooled(&texture);
            }
        }
    }

    /// Drop `sampler_lru` entries whose texture is gone, or is owned by `cache` again,
    /// and reconcile each live entry's byte weight against its live VRAM residency
    /// (`vram_accounting_size`, which drops to `0` while demoted to system RAM and
    /// restores automatically upon promotion back to VRAM).
    fn purge_untracked_entries(&mut self) {
        let mut live_vram_bytes = 0u64;
        self.sampler_lru.retain_mut(|(weak, bytes)| {
            let Some(texture) = weak.upgrade() else {
                return false;
            };
            let keep = !texture.is_disposed() && texture.cache_node().is_none();
            if !keep {
                texture.set_pressure_tracked(false);
                return false;
            }
            let vram_bytes = texture.vram_accounting_size();
            *bytes = vram_bytes;
            live_vram_bytes = live_vram_bytes.saturating_add(vram_bytes);
            true
        });
        self.sampler_lru_bytes = live_vram_bytes;
    }

    /// Bytes of sampled textures to evict when they exceed their budget, or `None` when
    /// the backend cannot report usage.
    ///
    /// Small cards start at [`SMALL_SAMPLER_TRIGGER_PCT`] of their VRAM. That is well before
    /// the headroom of [`Self::evict_for_vram_pressure`] is used up, which runs first for
    /// each new texture and would leave nothing to do here. Free space in the blocks of the
    /// backend does not count, as there is no shortage yet that it could make up for.
    /// Others keep 15% free. Usage does not include recent evictions yet, which would
    /// otherwise be repeated for each new texture until it does.
    fn vram_beyond_sampler_trigger(&self) -> Option<u64> {
        let (used_mib, budget_mib) = self.context.renderer().vram_usage_mib();
        let trigger_pct = if budget_mib <= SMALL_HEADROOM_MAX_BUDGET_MIB {
            SMALL_SAMPLER_TRIGGER_PCT
        } else {
            85
        };
        let trigger_mib = budget_mib * trigger_pct / 100;
        let beyond = used_mib.saturating_sub(trigger_mib) * 1024 * 1024;
        let in_flight = self
            .trim_in_flight
            .map_or(0, |trim| trim.bytes)
            .max(super::texture::async_evict_in_flight_bytes());
        (budget_mib > 0).then(|| beyond.saturating_sub(in_flight))
    }

    /// Track a newly created sampled storage texture and evict stale
    /// non-bindless sampled textures from their texture pools when host VRAM
    /// exceeds `sampler_budget_bytes`.
    ///
    /// The budget is a fixed share of the card's memory, so exceeding it only
    /// matters once VRAM is actually running out; until then evicting would
    /// just force reloads (`evict_for_vram_pressure` covers sudden growth).
    fn track_sampled_texture(&mut self, texture: &Arc<Texture<R>>) {
        let cur_frame = self.context.frame_number();
        texture.mark_sampler_owned();
        texture.touch_used_seq(self.context.sequence_number());
        texture.touch_used_frame(cur_frame);
        self.track_pooled(texture);

        // Nothing becomes cold within a frame, so look at most once in each.
        if self.sampler_lru_bytes <= self.sampler_budget_bytes
            || self.last_sampler_purge_frame == cur_frame
        {
            return;
        }
        self.last_sampler_purge_frame = cur_frame;
        self.purge_untracked_entries();
        let budget = self.sampler_budget_bytes;
        if self.sampler_lru_bytes <= budget {
            return;
        }
        let excess = self.sampler_lru_bytes - budget / 8 * 7;
        let (used_mib, budget_mib) = self.context.renderer().vram_usage_mib();
        let spilled = self.recent_spill_bytes();
        let wanted = self
            .vram_beyond_sampler_trigger()
            .map_or(excess, |bytes| excess.min(bytes));
        let mut freed = 0u64;
        let mut shared_pooled: Option<Vec<Arc<Texture<R>>>> = None;
        if wanted > 0 {
            let limits = sampler_budget_limits(self.sampler_lru_bytes, budget);
            let pooled: Vec<_> = self
                .sampler_lru
                .iter()
                .filter_map(|(weak, _)| weak.upgrade())
                .collect();
            let (cold, evict_freed) = select_coldest(pooled.iter(), wanted, cur_frame, &limits);
            self.evict_selected(&cold, cur_frame, EvictionCause::SamplerBudget);
            freed = evict_freed;
            shared_pooled = Some(pooled);
        }
        if budget_mib > 0 {
            let effective_used_mib = self.effective_used_mib(used_mib, budget_mib, 0);
            let spill_debt = self.spill_debt.map_or(0, |(_, debt)| debt);
            let (trigger_pct, target_pct) =
                sampler_demote_thresholds_pct(budget_mib, spilled, spill_debt);
            if effective_used_mib > budget_mib * trigger_pct / 100 {
                self.settle_proactive_demote(cur_frame, used_mib);
                let demote_in_flight = self
                    .proactive_demote_in_flight
                    .map_or(0, |pf| pf.bytes)
                    .max(super::texture::async_evict_in_flight_bytes());
                let vram_above_target = effective_used_mib
                    .saturating_sub(budget_mib * target_pct / 100)
                    .saturating_mul(1024 * 1024);
                let target = excess.min(vram_above_target).max(wanted);
                let rem = target
                    .saturating_sub(freed)
                    .saturating_sub(demote_in_flight);
                if rem > 0 {
                    let (reclaimed, _) = self.reclaim_cold_direct_bindless_with_caps(
                        rem,
                        cur_frame,
                        EvictionCause::SamplerBudget,
                        budget_mib,
                        spilled,
                        DEMOTE_MAX_BYTES_PER_TRIM,
                        DEMOTE_MAX_COUNT_PER_TRIM,
                        false,
                        false,
                        shared_pooled.as_deref(),
                    );
                    if reclaimed > 0 {
                        self.note_proactive_demote(cur_frame, reclaimed, used_mib);
                    }
                }
            }
        }
        self.note_trim(Instant::now(), freed, used_mib);
    }

    /// Decide whether a new ASTC texture is recompressed to BC7 (a quarter of the
    /// size of RGBA8). Has to be called before creating its host texture.
    ///
    /// Recompression turns on by itself for the first one on a small card, and once a
    /// slightly larger one runs out of VRAM. Textures that share data with `overlaps`
    /// follow them, so both have the same host format and can be copied into each other.
    fn choose_recompression(&mut self, texture: &Texture<R>, overlaps: &[Arc<Texture<R>>]) {
        if !texture.is_astc() || texture.recompresses_astc() {
            return;
        }
        if let Some(overlap) = overlaps.iter().find(|overlap| overlap.is_astc()) {
            texture.set_recompress_astc(overlap.recompresses_astc());
            return;
        }
        let renderer = self.context.renderer();
        let (used_mib, budget_mib) = renderer.vram_usage_mib();
        let host_ram_pressure = host_ram_triggers_astc_savings(
            self.host_ram_bytes,
            ryujinx_common::system_interop::process_resident_memory_mib(),
            self.context.is_ampere(),
        );
        if !self.auto_recompress
            && !auto_recompression_disabled()
            && (host_ram_pressure
                || needs_auto_recompression(used_mib, budget_mib, renderer.vram_spill_bytes()))
        {
            self.auto_recompress = true;
            tracing::info!(
                used_mib,
                budget_mib,
                host_ram_pressure,
                "VRAM or host RAM is limited; recompressing new ASTC textures to BC7"
            );
        }
        let giant_astc = !auto_recompression_disabled()
            && budget_mib > 0
            && budget_mib <= GIANT_ASTC_MAX_BUDGET_MIB
            && estimated_astc_bc7_bytes(&texture.info()).saturating_mul(4)
                >= GIANT_ASTC_RGBA8_BYTES;
        texture.set_recompress_astc(self.auto_recompress || giant_astc);
    }

    /// Decide whether the host texture of a new ASTC texture goes without the first level,
    /// which makes up three quarters of its size. Has to be called after
    /// [`Self::choose_recompression`], and before creating the host texture.
    ///
    /// BC7 takes 8 bits per texel, but ASTC with large blocks less than 4, so textures that
    /// easily fit into guest memory may not fit into the VRAM of a small card.
    /// Textures that share data with `overlaps` follow them, as only those with the same
    /// levels can be copied into each other.
    fn choose_astc_mip_drop(&self, texture: &Texture<R>, overlaps: &[Arc<Texture<R>>]) {
        use crate::graphics_config::VramUsageMode;

        /// Texels per block of the smallest blocks that grow significantly as BC7 (5x5).
        const MIN_BLOCK_TEXELS: u32 = 25;

        let mip_drop = astc_mip_drop_override();
        if mip_drop == Some(false) || !texture.is_astc() || !texture.recompresses_astc() {
            return;
        }
        let is_forced = mip_drop == Some(true);
        let renderer = self.context.renderer();
        let (used_mib, budget_mib) = renderer.vram_usage_mib();
        let spilled_bytes = renderer.vram_spill_bytes();
        let host_ram_pressure = host_ram_triggers_astc_savings(
            self.host_ram_bytes,
            ryujinx_common::system_interop::process_resident_memory_mib(),
            self.context.is_ampere(),
        );
        let under_pressure = host_ram_pressure
            || (budget_mib > 0
                && (spilled_bytes > 0
                    || used_mib.saturating_mul(100)
                        >= budget_mib.saturating_mul(MIP_DROP_PRESSURE_TRIGGER_PCT)));
        let info = texture.info();
        let is_giant_astc = budget_mib > 0
            && budget_mib <= GIANT_ASTC_MAX_BUDGET_MIB
            && estimated_astc_bc7_bytes(&info) >= GIANT_ASTC_BC7_BYTES;
        let min_dim = match self.context.config().vram_usage_mode {
            VramUsageMode::Conservative => 256,
            VramUsageMode::Balanced if is_forced || under_pressure => 256,
            VramUsageMode::Balanced => 512,
            VramUsageMode::Aggressive | VramUsageMode::HighEnd
                if is_forced || under_pressure || is_giant_astc =>
            {
                512
            }
            VramUsageMode::Aggressive | VramUsageMode::HighEnd => return,
        };
        let format = info.format_info;
        let block_texels = u32::from(format.block_width) * u32::from(format.block_height);
        let min_dim = if block_texels < 36 {
            min_dim.max(512)
        } else {
            min_dim
        };
        if info.is_linear
            || info.levels < 2
            || block_texels < MIN_BLOCK_TEXELS
            || info.width.max(info.height) < min_dim
            || info.samples() > 1
            || !matches!(
                info.target,
                Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray
            )
            || texture.is_sparse_virtual()
            // Might be a render target or copy destination, which needs all levels.
            || !texture.is_sampler_owned()
            // Hosts that support ASTC keep it as it is.
            || !can_recompress_astc_to_bc7(info.target, self.context.capabilities(), true)
        {
            return;
        }
        if !overlaps.is_empty() {
            // The storage, as a view may only have levels that were not left out.
            let is_dropped = overlaps
                .iter()
                .any(|overlap| overlap.is_astc() && overlap.storage_texture().dropped_mips() > 0);
            texture.set_dropped_mips(u8::from(is_dropped));
            return;
        }
        if is_forced
            || (budget_mib > 0 && budget_mib <= SMALL_HEADROOM_MAX_BUDGET_MIB)
            || under_pressure
            || is_giant_astc
        {
            texture.set_dropped_mips(1);
        }
    }

    /// Compute the inclusive `[l0_start, l0_end]` 64 MiB L0 slot range for a
    /// sparse virtual texture spanning `[va, va + size)`.
    #[inline]
    fn sparse_l0_span(va: u64, size: u64) -> (usize, usize) {
        const L0_SHIFT: u32 = 26;
        const MAX_L0_SLOT: usize = (1usize << 14) - 1;
        let len = size.max(1);
        let start_l0 = ((va >> L0_SHIFT) as usize).min(MAX_L0_SLOT);
        let end_l0 =
            ((va.saturating_add(len.saturating_sub(1)) >> L0_SHIFT) as usize).min(MAX_L0_SLOT);
        (start_l0, end_l0)
    }

    /// Rebuild `sparse_l0_slots` from live `sparse_textures`, preserving existing
    /// last-observed generations for already-tracked L0 slots and snapshotting new
    /// L0 slots when `memory_manager` is given.
    fn rebuild_sparse_l0_slots(&mut self, memory_manager: Option<&crate::memory::MemoryManager>) {
        let prev = std::mem::take(&mut self.sparse_l0_slots);
        let mut slots: Vec<usize> = Vec::new();
        for entry in &self.sparse_textures {
            let Some(tex) = entry.texture.upgrade() else {
                continue;
            };
            if tex.is_disposed() {
                continue;
            }
            slots.extend(entry.l0_start..=entry.l0_end);
        }
        slots.sort_unstable();
        slots.dedup();
        self.sparse_l0_slots.reserve(slots.len());
        for l0 in slots {
            let saved_gen = prev
                .binary_search_by_key(&l0, |&(slot, _)| slot)
                .ok()
                .map_or_else(
                    || memory_manager.map_or(u64::MAX, |mm| mm.l0_generation(l0)),
                    |idx| prev[idx].1,
                );
            self.sparse_l0_slots.push((l0, saved_gen));
        }
    }

    /// Fast lookup for an already-live native sparse virtual texture matching
    /// `info` without scanning multi-GiB page tables via `translate_first_mapped`.
    ///
    /// Does NOT run un-stamped `sync_sparse` inline: `TextureBindingsManager`'s
    /// bind-gated `sync_sparse_textures` drains `gpu_mod_pas` and advances
    /// `last_sparse_remap_gen` / `last_sparse_dirty_gen` before any draw or
    /// dispatch samples the texture.
    pub fn find_existing_sparse_texture(
        &mut self,
        info: &TextureInfo,
        memory_manager: &crate::memory::MemoryManager,
    ) -> Option<Arc<Texture<R>>> {
        let before_len = self.sparse_textures.len();
        let mut found: Option<Arc<Texture<R>>> = None;
        self.sparse_textures.retain(|entry| {
            let Some(tex) = entry.texture.upgrade() else {
                return false;
            };
            if tex.is_disposed() {
                return false;
            }
            if found.is_none() && tex.info() == *info {
                found = Some(tex);
            }
            true
        });
        if self.sparse_textures.len() != before_len {
            self.rebuild_sparse_l0_slots(Some(memory_manager));
        }
        let tex = found?;
        let cur_frame = self.context.frame_number();
        tex.touch_used_frame(cur_frame);
        if tex.is_in_sparse_reuse_cache() {
            self.sparse_reuse.touch_by_uid(tex.uid(), cur_frame);
        }
        Some(tex)
    }

    /// Find an existing live sparse virtual texture matching `info` or create
    /// a new Vulkan `SPARSE_BINDING | SPARSE_RESIDENCY` texture and perform its
    /// initial mapped-tile synchronization.
    pub fn find_or_create_sparse_texture(
        &mut self,
        info: TextureInfo,
        size_info: ryujinx_graphics_texture::size_info::SizeInfo,
        memory_manager: &crate::memory::MemoryManager,
    ) -> Arc<Texture<R>> {
        if let Some(tex) = self.find_existing_sparse_texture(&info, memory_manager) {
            return tex;
        }
        let total_size = size_info.total_size_u64;
        let (l0_start, l0_end) = Self::sparse_l0_span(info.gpu_address, total_size);
        let tex = Texture::new_sparse(
            Arc::clone(&self.context),
            Arc::clone(&self.physical_memory),
            info,
            size_info,
        );
        self.choose_recompression(&tex, &[]);
        tex.create_sparse_host_texture();
        let dirty_gen = super::sparse_virtual_texture::global_sparse_dirty_gen();
        {
            let _flush_src =
                super::texture::FlushSourceScope::enter(super::texture::FlushSource::Sparse);
            let mut flushed_tex: std::collections::HashSet<usize> =
                std::collections::HashSet::new();
            let mut pending_spans: Vec<(u64, u64)> = Vec::new();
            let mut pending_storages: Vec<Arc<Texture<R>>> = Vec::new();
            let textures = &self.textures;
            let flush_pm = &self.physical_memory;
            let flush_ctx = &self.context;
            let flush_diag = super::sparse_virtual_texture::sparse_diag_stats_enabled();
            let mut flush_pa = |pa: u64, size: u64| {
                if size > 0 {
                    pending_spans.push((pa, size));
                } else {
                    Self::flush_sparse_pa_spans(
                        textures,
                        flush_pm,
                        flush_ctx,
                        None,
                        &mut pending_spans,
                        &mut flushed_tex,
                        &mut pending_storages,
                        flush_diag,
                    );
                }
            };
            tex.sync_sparse(memory_manager, &[], &mut flush_pa);
            Self::flush_sparse_pa_spans(
                textures,
                flush_pm,
                flush_ctx,
                None,
                &mut pending_spans,
                &mut flushed_tex,
                &mut pending_storages,
                flush_diag,
            );
        }
        let was_empty = self.sparse_textures.is_empty();
        self.sparse_textures.push(SparseTextureEntry {
            texture: Arc::downgrade(&tex),
            base_va: info.gpu_address,
            total_size,
            l0_start,
            l0_end,
            dma_dirty_gen: AtomicU64::new(0),
            last_dma_dirty_gen: 0,
        });
        self.rebuild_sparse_l0_slots(Some(memory_manager));
        if was_empty {
            self.last_sparse_remap_gen = memory_manager.remap_generation();
            // The sync above may have left tiles to be retried.
            self.last_sparse_dirty_gen = dirty_gen;
            self.last_sparse_dma_dirty_bumps =
                self.sparse_dma_dirty_bumps.load(AtomicOrdering::Acquire);
        }
        tex
    }

    /// Batched GPU-to-guest flush across all disjoint coalesced sparse PA spans
    /// for one sparse texture sync. Retires overlapping async evictions in a
    /// single `MultiRange` scan, collects all unique overlapping GPU-modified
    /// dense storage textures across all spans, and when 2+ textures overlap,
    /// enqueues all GPU-to-staging copies back-to-back before waiting ONCE on
    /// the highest submitted sync point instead of stalling serially per span.
    #[allow(clippy::too_many_arguments)]
    fn flush_sparse_pa_spans(
        textures: &MultiRangeList<CachedTexture<R>>,
        physical_memory: &Arc<PhysicalMemory>,
        context: &Arc<GpuContext<R>>,
        buffer_cache: Option<&crate::memory::BufferCache>,
        spans: &mut Vec<(u64, u64)>,
        flushed_tex: &mut std::collections::HashSet<usize>,
        pending_storages: &mut Vec<Arc<Texture<R>>>,
        flush_diag: bool,
    ) {
        if spans.is_empty() {
            return;
        }
        let t_tex = flush_diag.then(Instant::now);
        let combined_range = if spans.len() == 1 {
            MultiRange::single(spans[0].0, spans[0].1)
        } else {
            let items: Vec<MemoryRange> = spans
                .iter()
                .map(|&(pa, size)| MemoryRange::new(pa, size))
                .collect();
            MultiRange::new(items)
        };
        super::texture::flush_pending_async_evictions_overlapping(
            physical_memory,
            context,
            &combined_range,
        );

        pending_storages.clear();
        for &(pa, size) in spans.as_slice() {
            textures.for_each_overlap_range(pa, size, |cand| {
                if !cand.texture.is_disposed()
                    && !cand.texture.is_sparse_virtual()
                    && !cand.texture.is_marked_superseded()
                    && !cand.texture.is_evicted_placeholder()
                    && cand.texture.is_gpu_modified()
                {
                    let storage = cand.texture.storage_texture();
                    if !storage.is_disposed()
                        && !storage.is_sparse_virtual()
                        && !storage.is_marked_superseded()
                        && !storage.is_evicted_placeholder()
                        && storage.is_gpu_modified()
                        && flushed_tex.insert(Arc::as_ptr(&storage) as usize)
                    {
                        pending_storages.push(storage);
                    }
                }
            });
        }

        if pending_storages.len() == 1 {
            pending_storages[0].flush_if_modified();
        } else if pending_storages.len() >= 2 {
            // Enqueue GPU->staging readback copies back-to-back in chunks
            // bounded by `MAX_ASYNC_EVICTION_IN_FLIGHT_{COUNT,BYTES}` so large
            // sparse flushes drain each chunk in ONE GPU wait instead of
            // overflowing into `rej[inf]` serial `get_data()` stalls.
            let mut sync_before = context.sync_number();
            for storage in pending_storages.as_slice() {
                let in_flight_cnt = super::texture::async_evict_in_flight_count();
                let in_flight_bytes = super::texture::async_evict_in_flight_bytes();
                let next_bytes = in_flight_bytes.saturating_add(storage.vram_accounting_size());
                if in_flight_cnt >= super::texture::MAX_ASYNC_EVICTION_IN_FLIGHT_COUNT - 1
                    || next_bytes > super::texture::MAX_ASYNC_EVICTION_IN_FLIGHT_BYTES as u64
                {
                    let sync_after = context.sync_number();
                    if sync_after != sync_before {
                        context.renderer().wait_sync(sync_after.wrapping_sub(1));
                        super::texture::flush_pending_async_evictions_overlapping(
                            physical_memory,
                            context,
                            &combined_range,
                        );
                        super::texture::drain_retired_eviction_buffers(context);
                        sync_before = context.sync_number();
                    } else if in_flight_cnt > 0 || in_flight_bytes > 0 {
                        super::texture::drain_retired_eviction_buffers(context);
                    }
                }
                let _batch_src =
                    super::texture::FlushSourceScope::enter(super::texture::FlushSource::VramEvict);
                storage.flush_if_modified();
            }
            let sync_after = context.sync_number();
            if sync_after != sync_before {
                context.renderer().wait_sync(sync_after.wrapping_sub(1));
                super::texture::flush_pending_async_evictions_overlapping(
                    physical_memory,
                    context,
                    &combined_range,
                );
                super::texture::drain_retired_eviction_buffers(context);
            }
        }
        pending_storages.clear();

        let tex_ns = t_tex.map_or(0, |t0| {
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
        });
        let t_buf = flush_diag.then(Instant::now);
        if let Some(bc) = buffer_cache {
            for &(pa, size) in spans.as_slice() {
                if bc.is_range_modified(pa, size) {
                    bc.flush_range(pa, size);
                }
            }
        }
        let buf_ns = t_buf.map_or(0, |t0| {
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
        });
        if flush_diag {
            super::sparse_virtual_texture::record_sparse_flush_split(tex_ns, buf_ns);
        }
        spans.clear();
    }

    /// Whether any sparse virtual textures are currently live in this cache.
    #[inline]
    #[must_use]
    pub fn has_sparse_textures_live(&self) -> bool {
        !self.sparse_textures.is_empty()
    }

    /// Lock-free check of whether any live sparse virtual texture has pending
    /// remap, GPU-alias, CPU, or DMA dirty events awaiting
    /// [`Self::sync_sparse_textures`].
    #[inline]
    #[must_use]
    pub fn has_dirty_sparse_textures(&self, memory_manager: &crate::memory::MemoryManager) -> bool {
        if self.sparse_textures.is_empty() {
            return false;
        }
        memory_manager.remap_generation() != self.last_sparse_remap_gen
            || super::sparse_virtual_texture::global_sparse_dirty_gen()
                != self.last_sparse_dirty_gen
            || self.sparse_dma_dirty_bumps.load(AtomicOrdering::Acquire)
                != self.last_sparse_dma_dirty_bumps
    }

    /// Incrementally synchronize all live sparse virtual textures when needed.
    ///
    /// Triggered by GPU page-table remaps (`NVGPU_AS_IOCTL_REMAP`), DMA writes,
    /// GPU-alias writes, or tracked CPU writes; fast-paths in ~1-2 ns when idle.
    pub fn sync_sparse_textures(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        buffer_cache: Option<&crate::memory::BufferCache>,
    ) {
        if self.sparse_textures.is_empty() {
            return;
        }
        static SPARSE_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static PROBE_TICK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let diag = *SPARSE_DIAG.get_or_init(|| std::env::var_os("RYUJINX_SPARSE_DIAG").is_some());
        if diag {
            let tick = PROBE_TICK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if tick > 0 && tick % 25_000 == 0 {
                self.diag_probe_sparse_overlaps(tick, buffer_cache);
            }
        }
        let remap_gen = memory_manager.remap_generation();
        let dirty_gen = super::sparse_virtual_texture::global_sparse_dirty_gen();
        let cur_dma_bumps = self.sparse_dma_dirty_bumps.load(AtomicOrdering::Acquire);
        let remap_changed = remap_gen != self.last_sparse_remap_gen;
        let dirty_changed = dirty_gen != self.last_sparse_dirty_gen;
        let dma_delta = cur_dma_bumps.wrapping_sub(self.last_sparse_dma_dirty_bumps);
        if !remap_changed && !dirty_changed && dma_delta == 0 {
            return;
        }
        let dirty_delta = dirty_gen.wrapping_sub(self.last_sparse_dirty_gen);
        let had_unknown_dirty_gen = self.last_sparse_dirty_gen == u64::MAX;
        self.last_sparse_remap_gen = remap_gen;
        self.last_sparse_dirty_gen = dirty_gen;
        self.last_sparse_dma_dirty_bumps = cur_dma_bumps;

        let mut changed_l0s: Vec<usize> = Vec::new();
        if remap_changed && !self.sparse_l0_slots.is_empty() {
            for (l0, last_gen) in &mut self.sparse_l0_slots {
                let cur = memory_manager.l0_generation(*l0);
                if cur != *last_gen {
                    *last_gen = cur;
                    changed_l0s.push(*l0);
                }
            }
        }

        let gpu_mod_pas = if dirty_changed {
            super::sparse_virtual_texture::drain_pending_gpu_mod_pas()
        } else {
            Vec::new()
        };
        // If every `global_sparse_dirty_gen()` bump since the last sync came
        // from `invalidate_sparse_va_range` (exact 1:1 with `dma_delta`) and
        // `gpu_mod_pas` is empty, only the specific sparse textures whose own
        // `dma_dirty_gen` advanced (or whose L0 slot remapped) need syncing.
        let needs_all_sparse = had_unknown_dirty_gen
            || !gpu_mod_pas.is_empty()
            || (dirty_changed && dirty_delta != dma_delta);

        if !needs_all_sparse && changed_l0s.is_empty() && dma_delta == 0 {
            return;
        }

        let _flush_src =
            super::texture::FlushSourceScope::enter(super::texture::FlushSource::Sparse);
        let mut flushed_tex: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut pending_spans: Vec<(u64, u64)> = Vec::new();
        let mut pending_storages: Vec<Arc<Texture<R>>> = Vec::new();
        let textures = &self.textures;
        let flush_pm = &self.physical_memory;
        let flush_ctx = &self.context;
        let flush_diag = super::sparse_virtual_texture::sparse_diag_stats_enabled();
        let mut flush_pa = |pa: u64, size: u64| {
            if size > 0 {
                pending_spans.push((pa, size));
            } else {
                Self::flush_sparse_pa_spans(
                    textures,
                    flush_pm,
                    flush_ctx,
                    buffer_cache,
                    &mut pending_spans,
                    &mut flushed_tex,
                    &mut pending_storages,
                    flush_diag,
                );
            }
        };

        let before_len = self.sparse_textures.len();
        self.sparse_textures.retain_mut(|entry| {
            let entry_dma_gen = entry.dma_dirty_gen.load(AtomicOrdering::Acquire);
            let entry_dma_dirty = entry_dma_gen != entry.last_dma_dirty_gen;
            let entry_l0_dirty = !changed_l0s.is_empty()
                && changed_l0s
                    .iter()
                    .any(|&l0| l0 >= entry.l0_start && l0 <= entry.l0_end);
            if !needs_all_sparse && !entry_dma_dirty && !entry_l0_dirty {
                return entry.texture.strong_count() > 0;
            }
            let Some(tex) = entry.texture.upgrade() else {
                return false;
            };
            if tex.is_disposed() {
                return false;
            }
            if tex.is_in_sparse_reuse_cache() {
                return true;
            }
            entry.last_dma_dirty_gen = entry_dma_gen;
            tex.sync_sparse(memory_manager, &gpu_mod_pas, &mut flush_pa);
            true
        });
        Self::flush_sparse_pa_spans(
            textures,
            flush_pm,
            flush_ctx,
            buffer_cache,
            &mut pending_spans,
            &mut flushed_tex,
            &mut pending_storages,
            flush_diag,
        );
        if self.sparse_textures.len() != before_len {
            self.rebuild_sparse_l0_slots(Some(memory_manager));
        }
    }

    fn diag_probe_sparse_overlaps(
        &self,
        tick: u64,
        buffer_cache: Option<&crate::memory::BufferCache>,
    ) {
        for entry in &self.sparse_textures {
            let Some(stex) = entry.texture.upgrade() else {
                continue;
            };
            if stex.is_disposed() {
                continue;
            }
            let sinfo = stex.info();
            let pas = stex.sparse_mapped_pas();
            if pas.is_empty() {
                continue;
            }
            let mut tex_hits = 0usize;
            let mut tex_mod_hits = 0usize;
            let mut buf_mod_hits = 0usize;
            let mut sample_tex_msg = String::new();
            let mut sample_buf_msg = String::new();
            for &(va, pa) in &pas {
                let mut hit_here = false;
                self.textures.for_each_overlap_range(pa, 65_536, |cand| {
                    if cand.texture.is_disposed() {
                        return;
                    }
                    hit_here = true;
                    let gmod = cand.texture.is_gpu_modified();
                    if gmod {
                        tex_mod_hits += 1;
                    }
                    if sample_tex_msg.is_empty() || (gmod && !sample_tex_msg.contains("gmod=true")) {
                        let ci = cand.texture.info();
                        sample_tex_msg = format!(
                            "va={:#x}->{:#x} {}x{}x{} {:?} lin={} gmod={gmod} sparse_va={va:#x} pa={pa:#x}",
                            ci.gpu_address,
                            cand.range.base_address(),
                            ci.width,
                            ci.height,
                            ci.depth_or_layers,
                            ci.format_info.format,
                            ci.is_linear,
                        );
                    }
                });
                if hit_here {
                    tex_hits += 1;
                }
                if let Some(bc) = buffer_cache {
                    if bc.is_range_modified(pa, 65_536) {
                        buf_mod_hits += 1;
                        if sample_buf_msg.is_empty() {
                            sample_buf_msg = format!("sparse_va={va:#x} pa={pa:#x}");
                        }
                    }
                }
            }
            eprintln!(
                "[sparse-ov] tick={tick} va={:#x} {}x{}x{} {:?} mapped={} tex_ov={tex_hits}(gmod={tex_mod_hits}) buf_mod={buf_mod_hits} ex_tex=[{sample_tex_msg}] ex_buf=[{sample_buf_msg}]",
                sinfo.gpu_address,
                sinfo.width,
                sinfo.height,
                sinfo.depth_or_layers,
                sinfo.format_info.format,
                pas.len(),
            );
        }
    }

    /// Notify live sparse virtual textures of a DMA write over `[gpu_va, gpu_va + size)`.
    pub fn invalidate_sparse_va_range(&self, gpu_va: u64, size: u64) {
        if self.sparse_textures.is_empty() || size == 0 {
            return;
        }
        let (q_start, q_end) = Self::sparse_l0_span(gpu_va, size);
        let end = gpu_va.saturating_add(size);
        for entry in &self.sparse_textures {
            if q_end < entry.l0_start || q_start > entry.l0_end {
                continue;
            }
            let tex_end = entry.base_va.saturating_add(entry.total_size);
            if gpu_va.max(entry.base_va) >= end.min(tex_end) {
                continue;
            }
            if let Some(tex) = entry.texture.upgrade() {
                if !tex.is_disposed() {
                    entry.dma_dirty_gen.fetch_add(1, AtomicOrdering::Release);
                    self.sparse_dma_dirty_bumps
                        .fetch_add(1, AtomicOrdering::Release);
                    tex.mark_sparse_va_dirty(gpu_va, size);
                }
            }
        }
    }

    /// Handle GPU virtual address unmap/remap events on `unmapped` physical
    /// regions (mirrors C# `TextureCache.MemoryUnmappedHandler`).
    ///
    /// Marks every overlapping cached texture as unmapped (clearing GPU-modified
    /// flags on the unmapped slices) and returns the list of live textures
    /// whose pool mappings must be refreshed after the page-table update
    /// finishes.
    ///
    /// A fully mapped texture leaves the tracking list once a pool has confirmed
    /// its mapping: any later change to it must unmap one of its own pages and
    /// is reported here again as an overlap. Without this the list only grows
    /// and every remap rechecks every texture ever touched by one.
    pub fn memory_unmapped_handler(&mut self, unmapped: &MultiRange) -> Vec<Arc<Texture<R>>> {
        for evicted in self.tbo_reuse.evict_overlapping(unmapped) {
            evicted.unmapped(unmapped);
            let _ = evicted.decrement_reference_count();
        }
        let overlaps = self.find_overlaps(unmapped);
        for tex in &overlaps {
            tex.unmapped(unmapped);
        }
        if overlaps.is_empty() && self.partially_mapped_textures.is_empty() {
            return Vec::new();
        }
        if !overlaps.is_empty() {
            self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
        }
        for tex in &overlaps {
            let already = self
                .partially_mapped_textures
                .iter()
                .any(|w| w.upgrade().is_some_and(|e| Arc::ptr_eq(&e, tex)));
            if !already {
                self.partially_mapped_textures.push(Arc::downgrade(tex));
            }
        }
        let mut live = Vec::with_capacity(self.partially_mapped_textures.len());
        self.partially_mapped_textures.retain(|w| {
            if let Some(t) = w.upgrade() {
                if !t.is_disposed() && (t.changed_mapping() || t.is_partially_mapped()) {
                    live.push(t);
                    return true;
                }
            }
            false
        });
        live
    }

    /// Configure the `AutoDeleteCache`'s memory budget from the host CPU memory
    /// size and the backend's reported GPU memory, or what is available of it on
    /// small cards. Mirrors C# `TextureCache.Initialize`.
    ///
    /// # Panics
    ///
    /// Panics if GPU capabilities are unavailable (call after `set_gpu_thread`).
    pub fn initialize(&mut self, cpu_memory_size: u64) {
        self.host_ram_bytes = cpu_memory_size;
        let maximum_gpu_memory = self.context.capabilities().maximum_gpu_memory;
        let mode = self.context.config().vram_usage_mode;
        let (_, live_budget_mib) = self.context.renderer().vram_usage_mib();
        let effective_gpu_memory =
            Self::effective_gpu_memory(mode, maximum_gpu_memory, live_budget_mib);
        self.sampler_budget_bytes = Self::sampler_budget_for_mode(mode, effective_gpu_memory);
        self.cache
            .initialize_with_mode(effective_gpu_memory, cpu_memory_size, mode);
    }

    /// The GPU context this cache belongs to.
    #[must_use]
    pub const fn context(&self) -> &Arc<GpuContext<R>> {
        &self.context
    }

    /// The physical memory this cache's textures are mapped in.
    #[must_use]
    pub const fn physical_memory(&self) -> &Arc<PhysicalMemory> {
        &self.physical_memory
    }

    /// Index a texture by its current guest range (used by the find/create
    /// path when a new texture is registered).
    pub fn add_to_index(&mut self, texture: &Arc<Texture<R>>) {
        let range = texture.range();
        let is_standalone_tbo = texture.is_buffer_texture() && !texture.is_view();
        if !is_standalone_tbo {
            if !texture.info().is_linear && Self::range_byte_size(&range) >= 1024 * 1024 {
                self.large_bl_gen = self.large_bl_gen.wrapping_add(1);
            }
            self.index_gen = self.index_gen.wrapping_add(1);
            self.bump_generation_for_range(&range);
        }
        if !texture.is_view() && !is_standalone_tbo {
            let cur_frame = self.context.frame_number();
            let reloads = self.evictions.take_reloads(&range, cur_frame);
            if reloads > 0 {
                RELOADS.fetch_add(1, AtomicOrdering::Relaxed);
                texture.set_eviction_reloads(reloads);
            }
        }
        self.textures.add(CachedTexture {
            texture: Arc::clone(texture),
            range,
        });
    }

    #[inline]
    fn range_byte_size(range: &MultiRange) -> u64 {
        let mut total = 0u64;
        for i in 0..range.count() {
            total = total.saturating_add(range.get_sub_range(i).size());
        }
        total
    }

    #[inline]
    fn bump_generation_for_range(&mut self, range: &MultiRange) {
        for sub in range.ranges() {
            if sub.is_unmapped() || sub.size() == 0 {
                continue;
            }
            let start_b = sub.address() >> 26;
            let end_b = sub.end_address().saturating_sub(1) >> 26;
            if end_b.saturating_sub(start_b) >= 63 {
                self.bump_all_64m_buckets();
                return;
            }
            for b in start_b..=end_b {
                let idx = (b & 63) as usize;
                self.gen_by_64m[idx] = self.gen_by_64m[idx].wrapping_add(1);
            }
        }
    }

    #[inline]
    fn bump_all_64m_buckets(&mut self) {
        for g in &mut self.gen_by_64m {
            *g = g.wrapping_add(1);
        }
    }

    /// Generation counter of the range index. While it is unchanged, a range that
    /// no texture overlapped stays that way.
    #[inline]
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.index_gen
    }

    /// Generation counter for the 64 MiB physical-address bucket containing `pa`.
    /// While unchanged, no texture entered or left this 64 MiB physical region.
    #[inline]
    #[must_use]
    pub const fn generation_for_64m_bucket(&self, pa: u64) -> u64 {
        self.gen_by_64m[((pa >> 26) & 63) as usize]
    }

    /// Generation counter for large (`>= 1 MiB`) cached block-linear textures.
    #[must_use]
    pub const fn large_block_linear_generation(&self) -> u64 {
        self.large_bl_gen
    }

    /// Generation counter for render-target / overlapping texture cache state.
    #[inline]
    #[must_use]
    pub const fn rt_cache_generation(&self) -> u64 {
        self.rt_cache_gen
    }

    /// Returns sorted, merged `[start_pa, end_pa)` physical intervals covered
    /// by live large (`>= 1 MiB`) block-linear textures in this cache.
    ///
    /// Cached internally keyed by [`Self::large_block_linear_generation`] so
    /// repeated BDA page-table remaps skip rescanning and re-sorting all cached
    /// textures when no large block-linear texture entered or left the index.
    #[must_use]
    pub fn collect_large_block_linear_pa_ranges(&self) -> Vec<(u64, u64)> {
        let cur_gen = self.large_bl_gen;
        let mut cache = self.large_bl_pa_cache.lock();
        if cache.cached_gen == cur_gen {
            return cache.merged.clone();
        }
        let LargeBlRangeCache {
            cached_gen,
            intervals_scratch,
            merged,
            ..
        } = &mut *cache;
        intervals_scratch.clear();
        self.textures
            .for_each_overlap_range(0, u64::MAX, |candidate| {
                let tex = &candidate.texture;
                if tex.is_disposed() || tex.info().is_linear {
                    return;
                }
                if Self::range_byte_size(&candidate.range) < 1024 * 1024 {
                    return;
                }
                for i in 0..candidate.range.count() {
                    let sub = candidate.range.get_sub_range(i);
                    let addr = sub.address();
                    let size = sub.size();
                    if addr != crate::memory::PTE_UNMAPPED && size != 0 {
                        intervals_scratch.push((addr, addr.saturating_add(size)));
                    }
                }
            });
        intervals_scratch.sort_unstable();
        merged.clear();
        for &(s, e) in intervals_scratch.iter() {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        *cached_gen = cur_gen;
        #[cfg(test)]
        {
            cache.rebuilds += 1;
        }
        cache.merged.clone()
    }

    /// All cached textures whose range overlaps `range`.
    #[must_use]
    pub fn find_overlaps(&self, range: &MultiRange) -> Vec<Arc<Texture<R>>> {
        let mut live = Vec::new();
        self.textures.for_each_overlap_multi(range, |c| {
            if !c.texture.is_disposed() {
                live.push(Arc::clone(&c.texture));
            }
        });
        live
    }

    /// [`Self::find_overlaps`], additionally dropping disposed textures it comes
    /// across from the index. A storage texture kept alive only by its views is
    /// disposed together with the last view, without passing through
    /// [`Self::remove_texture_from_cache`].
    fn find_overlaps_and_purge(&mut self, range: &MultiRange) -> Vec<Arc<Texture<R>>> {
        let mut live = Vec::new();
        let mut dead = Vec::new();
        self.textures.for_each_overlap_multi(range, |c| {
            if c.texture.is_disposed() {
                dead.push(Arc::clone(&c.texture));
            } else {
                live.push(Arc::clone(&c.texture));
            }
        });
        for texture in &dead {
            self.remove_texture_from_cache(texture);
        }
        live
    }

    /// Number of textures in the range index.
    #[must_use]
    pub fn indexed_count(&self) -> usize {
        self.textures.count()
    }

    /// Releases every cached texture and breaks all `Arc<Texture<R>>` parent/view
    /// and copy-dependency cycles so `GpuContext`, `ThreadedRenderer`, and
    /// `VulkanDevice` drop deterministically on session shutdown.
    pub fn dispose(&mut self) {
        super::texture::cancel_pending_async_evictions(&self.physical_memory, &self.context);
        let mut to_dispose = self.cache.drain_all();
        to_dispose.extend(self.tbo_reuse.drain_all());
        to_dispose.extend(self.sparse_reuse.drain_all());
        self.textures.for_each_overlap_range(0, u64::MAX, |c| {
            to_dispose.push(Arc::clone(&c.texture));
        });
        self.textures = MultiRangeList::new();
        self.large_bl_gen = self.large_bl_gen.wrapping_add(1);
        {
            let mut bl_cache = self.large_bl_pa_cache.lock();
            bl_cache.cached_gen = u64::MAX;
            bl_cache.intervals_scratch.clear();
            bl_cache.merged.clear();
        }
        self.index_gen = self.index_gen.wrapping_add(1);
        self.bump_all_64m_buckets();
        for entry in self.sparse_textures.drain(..) {
            if let Some(tex) = entry.texture.upgrade() {
                to_dispose.push(tex);
            }
        }
        self.sparse_l0_slots.clear();
        for (w, _) in self.sampler_lru.drain(..) {
            if let Some(tex) = w.upgrade() {
                to_dispose.push(tex);
            }
        }
        self.sampler_lru_bytes = 0;
        self.partially_mapped_textures.clear();
        for tex in to_dispose {
            tex.dispose_for_shutdown();
        }
        ANY_TEXTURE_EVICTION.store(false, AtomicOrdering::Release);
        host_data_cache::clear();
    }

    /// Print a live `TextureCache` breakdown to stderr (`RYUJINX_DIAG_STATS=1`).
    pub fn dump_diag_stats(&self) {
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut total_cnt = 0usize;
        let mut sparse_cnt = 0usize;
        let mut direct_bindless_cnt = 0usize;
        let mut sysram_cnt = 0usize;
        let mut placeholder_cnt = 0usize;
        let mut total_guest = 0u64;
        let mut total_host = 0u64;
        let mut total_sysram = 0u64;
        let mut by_fmt: std::collections::HashMap<String, (usize, u64)> =
            std::collections::HashMap::new();
        let mut largest: Vec<(u64, String)> = Vec::new();

        let mut visit = |tex: &Arc<Texture<R>>, guest_bytes: u64| {
            if tex.is_disposed() {
                return;
            }
            let ptr = Arc::as_ptr(tex) as usize;
            if !seen.insert(ptr) {
                return;
            }
            total_cnt += 1;
            let host_bytes = tex.cache_accounting_size();
            total_guest = total_guest.saturating_add(guest_bytes);
            total_host = total_host.saturating_add(host_bytes);
            if tex.is_sparse_virtual() {
                sparse_cnt += 1;
            }
            if tex.is_direct_bindless_pinned() {
                direct_bindless_cnt += 1;
            }
            if tex.is_in_system_memory() {
                sysram_cnt += 1;
                total_sysram = total_sysram.saturating_add(host_bytes);
            }
            if tex.is_evicted_placeholder() {
                placeholder_cnt += 1;
            }
            let info = tex.info();
            let fmt_key = format!("{:?}", info.format_info.format);
            let e = by_fmt.entry(fmt_key.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 = e.1.saturating_add(host_bytes);
            if host_bytes >= 8 * 1024 * 1024 {
                largest.push((
                    host_bytes,
                    format!(
                        "{}x{}x{}x{}({fmt_key},lin={},sp={},db={})={}MiB",
                        info.width,
                        info.height,
                        info.depth_or_layers,
                        info.levels,
                        u8::from(info.is_linear),
                        u8::from(tex.is_sparse_virtual()),
                        u8::from(tex.is_direct_bindless_pinned()),
                        host_bytes / (1024 * 1024),
                    ),
                ));
            }
        };

        self.textures.for_each_overlap_range(0, u64::MAX, |c| {
            visit(&c.texture, Self::range_byte_size(&c.range));
        });
        for entry in &self.sparse_textures {
            if let Some(t) = entry.texture.upgrade() {
                visit(&t, 0);
            }
        }
        let mut fmts: Vec<(u64, usize, String)> =
            by_fmt.into_iter().map(|(k, (c, s))| (s, c, k)).collect();
        fmts.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let fmt_str: Vec<String> = fmts
            .iter()
            .take(10)
            .map(|(s, c, k)| format!("{k}:{c}={}MiB", s / (1024 * 1024)))
            .collect();
        largest.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let top_str: Vec<String> = largest.into_iter().take(12).map(|(_, s)| s).collect();
        let (demote_cnt, demote_bytes) = take_demoted_sysram_stats();
        let (ph_cnt, ph_bytes) = take_evicted_placeholder_stats();
        eprintln!(
            "[diag-tex] live={total_cnt} (sparse={sparse_cnt} db={direct_bindless_cnt} sysram={sysram_cnt}/{}MiB ph={placeholder_cnt}) guest={}MiB host={}MiB sysram={}MiB demote={demote_cnt}({}MiB) evict_ph={ph_cnt}({}MiB) | auto_del={}/{}MiB | samp_lru={}({}MiB/{}MiB) | fmts=[{}] | top=[{}]",
            total_sysram / (1024 * 1024),
            total_guest / (1024 * 1024),
            total_host / (1024 * 1024),
            total_sysram / (1024 * 1024),
            demote_bytes / (1024 * 1024),
            ph_bytes / (1024 * 1024),
            self.cache.total_size() / (1024 * 1024),
            self.cache.max_cache_memory_usage() / (1024 * 1024),
            self.sampler_lru.len(),
            self.sampler_lru_bytes / (1024 * 1024),
            self.sampler_budget_bytes / (1024 * 1024),
            fmt_str.join(", "),
            top_str.join(", "),
        );
    }

    /// Lift a texture to the most-recently-used position of the deletion cache,
    /// keeping it alive (and removing any evicted texture from the range index).
    /// Mirrors C# `TextureCache.Lift`.
    pub fn lift(&mut self, texture: &Arc<Texture<R>>) {
        super::texture::drain_retired_eviction_buffers(&self.context);
        let _flush_src =
            super::texture::FlushSourceScope::enter(super::texture::FlushSource::AutoDelete);
        let cur_frame = self.context.frame_number();
        if let Some(evicted) = self.cache.lift_with_frame(texture, cur_frame, 8) {
            self.remove_texture_from_cache(&evicted);
        }
        for evicted in self.cache.evict_over_budget_idle(16, cur_frame, 8) {
            self.remove_texture_from_cache(&evicted);
        }
        self.adopt_orphans();
    }

    /// [`Self::lift`] several textures, but only look once for others to evict if they
    /// exceed the budget by far. None of `textures` is evicted to make room for the rest.
    pub fn lift_batch(&mut self, textures: &[Arc<Texture<R>>]) {
        super::texture::drain_retired_eviction_buffers(&self.context);
        let _flush_src =
            super::texture::FlushSourceScope::enter(super::texture::FlushSource::AutoDelete);
        let cur_frame = self.context.frame_number();
        for texture in textures {
            texture.touch_used_frame(cur_frame);
        }
        for texture in textures {
            // Past the hard limit of the texture count, even those in use are evicted.
            if texture.is_disposed() {
                continue;
            }
            if let Some(evicted) = self.cache.lift_with_frame(texture, cur_frame, 8) {
                self.remove_texture_from_cache(&evicted);
            }
        }
        for evicted in self.cache.evict_over_budget_idle(16, cur_frame, 8) {
            self.remove_texture_from_cache(&evicted);
        }
        self.adopt_orphans();
    }

    /// Like [`Self::lift_batch`], but preserves each texture's existing
    /// `last_used_frame` instead of stamping `cur_frame` so cold textures
    /// evicted from overwritten TIC slots remain cold and immediately eligible
    /// for LRU and VRAM-pressure eviction.
    pub fn lift_batch_preserving_age(&mut self, textures: &[Arc<Texture<R>>]) {
        super::texture::drain_retired_eviction_buffers(&self.context);
        let _flush_src =
            super::texture::FlushSourceScope::enter(super::texture::FlushSource::AutoDelete);
        let cur_frame = self.context.frame_number();
        for texture in textures {
            if texture.is_disposed() {
                continue;
            }
            if let Some(evicted) = self
                .cache
                .lift_with_frame_preserving_age(texture, cur_frame, 8)
            {
                self.remove_texture_from_cache(&evicted);
            }
        }
        for evicted in self.cache.evict_over_budget_idle(16, cur_frame, 8) {
            self.remove_texture_from_cache(&evicted);
        }
        self.adopt_orphans();
    }

    /// Park a clean standalone `Target::TextureBuffer` evicted from a rotating
    /// TIC slot into the bounded `TboReuseCache` (0 MiB VRAM) so subsequent
    /// resolves reuse its live `VkBufferView` and validated `TextureTboBacking`
    /// instead of destroying and recreating it.
    pub(crate) fn lift_tbo(&mut self, texture: &Arc<Texture<R>>) {
        if texture.is_disposed()
            || !texture.is_buffer_texture()
            || texture.is_view()
            || texture.is_sparse_virtual()
            || texture.changed_mapping()
        {
            return;
        }
        let _ = self.remove_texture_from_cache(texture);
        let evicted = self.tbo_reuse.insert_or_touch(texture);
        for ev in evicted {
            if ev.decrement_reference_count_for_tbo_evict() {
                let _ = self.remove_texture_from_cache(&ev);
            }
        }
    }

    /// Promotes a `Target::TextureBuffer` out of `TboReuseCache` back into
    /// the active range index after a pool slot has taken a reference on it,
    /// releasing the reuse-cache's hold without allowing refcount to hit zero.
    pub(crate) fn promote_tbo_from_reuse(&mut self, texture: &Arc<Texture<R>>) {
        if !texture.is_in_tbo_reuse_cache() {
            return;
        }
        if let Some(promoted) = self.tbo_reuse.remove_by_uid(texture.uid()) {
            if !promoted.is_disposed() {
                self.add_to_index(&promoted);
            }
            if promoted.decrement_reference_count_for_tbo_evict() {
                let _ = self.remove_texture_from_cache(&promoted);
            }
        }
    }

    /// Number of dormant `Target::TextureBuffer` views currently parked in the
    /// bounded TBO reuse cache.
    #[inline]
    #[must_use]
    pub(crate) fn tbo_reuse_len(&self) -> usize {
        self.tbo_reuse.len()
    }

    /// Park a sole-referenced native sparse virtual texture evicted from an
    /// overwritten TIC slot into the bounded `SparseReuseCache` (cap = 16,
    /// idle TTL = 180 frames, evicted under VRAM pressure) so rotating ring
    /// wraps reuse its live sparse `VkImage` and mapped tiles instead of
    /// disposing and recreating it from scratch.
    pub(crate) fn lift_sparse(&mut self, texture: &Arc<Texture<R>>) {
        if texture.is_disposed() || !texture.is_sparse_virtual() {
            return;
        }
        let cur_frame = self.context.frame_number();
        let evicted = self.sparse_reuse.insert_or_touch(texture, cur_frame);
        let mut any_disposed = false;
        for ev in evicted {
            if ev.decrement_reference_count_for_sparse_evict() {
                any_disposed = true;
            }
        }
        if any_disposed {
            self.prune_dead_sparse_entries();
        }
    }

    /// Promotes a native sparse virtual texture out of `SparseReuseCache`
    /// after a pool slot has taken a reference on it, releasing the reuse
    /// cache's hold without letting refcount hit zero.
    pub(crate) fn promote_sparse_from_reuse(&mut self, texture: &Arc<Texture<R>>) {
        if !texture.is_in_sparse_reuse_cache() {
            return;
        }
        if let Some(promoted) = self.sparse_reuse.remove_by_uid(texture.uid()) {
            // Re-arm `sync_sparse_textures` so any remaps, DMA writes, or GPU
            // alias writes that landed while parked are caught up before use.
            self.last_sparse_remap_gen = u64::MAX;
            self.last_sparse_dirty_gen = u64::MAX;
            if promoted.decrement_reference_count_for_sparse_evict() {
                self.prune_dead_sparse_entries();
            }
        }
    }

    /// Evicts any dormant sparse virtual textures in `SparseReuseCache` that
    /// have been idle for at least [`SPARSE_REUSE_IDLE_TTL_FRAMES`] frames.
    pub(crate) fn evict_idle_sparse_reuse(&mut self, cur_frame: u64) {
        if self.sparse_reuse.is_empty() {
            return;
        }
        let evicted = self
            .sparse_reuse
            .evict_idle(cur_frame, SPARSE_REUSE_IDLE_TTL_FRAMES);
        let mut any_disposed = false;
        for ev in evicted {
            if ev.decrement_reference_count_for_sparse_evict() {
                any_disposed = true;
            }
        }
        if any_disposed {
            self.prune_dead_sparse_entries();
        }
    }

    /// Evicts oldest dormant sparse virtual textures under VRAM pressure.
    fn evict_sparse_reuse_for_pressure(&mut self, max_count: usize) {
        let evicted = self.sparse_reuse.evict_oldest(max_count);
        let mut any_disposed = false;
        for ev in evicted {
            if ev.decrement_reference_count_for_sparse_evict() {
                any_disposed = true;
            }
        }
        if any_disposed {
            self.prune_dead_sparse_entries();
        }
    }

    fn prune_dead_sparse_entries(&mut self) {
        let before = self.sparse_textures.len();
        self.sparse_textures
            .retain(|entry| entry.texture.upgrade().is_some_and(|t| !t.is_disposed()));
        if self.sparse_textures.len() != before {
            self.rebuild_sparse_l0_slots(None);
        }
    }

    /// Number of dormant native sparse virtual textures currently parked in the
    /// bounded sparse reuse cache.
    #[inline]
    #[must_use]
    pub(crate) fn sparse_reuse_len(&self) -> usize {
        self.sparse_reuse.len()
    }

    /// Mark a texture as used in this frame that no pool slot refers to, so that the
    /// deletion cache, which keeps it alive, takes others for the least recently used ones.
    ///
    /// Pools do so by [`Self::lift_batch`] when a slot is overwritten.
    pub(crate) fn touch(&mut self, texture: &Texture<R>) {
        self.cache.touch(texture, self.context.frame_number());
    }

    /// See [`AutoDeleteCache::least_recently_used`].
    #[cfg(test)]
    pub(crate) fn least_recently_used(&self) -> Option<&Arc<Texture<R>>> {
        self.cache.least_recently_used()
    }

    /// Register a newly created non-sampler texture with the deletion cache,
    /// dropping whatever that evicts from the range index. Textures used within
    /// the last few frames are not evicted to make room.
    fn add_to_deletion_cache(&mut self, texture: &Arc<Texture<R>>) {
        super::texture::drain_retired_eviction_buffers(&self.context);
        let _flush_src =
            super::texture::FlushSourceScope::enter(super::texture::FlushSource::AutoDelete);
        let cur_frame = self.context.frame_number();
        if let Some(evicted) = self.cache.add_with_frame(texture, cur_frame, 8) {
            self.remove_texture_from_cache(&evicted);
        }
        for evicted in self.cache.evict_over_budget_idle(16, cur_frame, 8) {
            self.remove_texture_from_cache(&evicted);
        }
        self.adopt_orphans();
    }

    /// Find an already-cached texture that exactly matches `info` at guest
    /// `address`, preferring the most recently GPU-modified candidate. Returns
    /// `None` if no exact match is registered.
    ///
    /// This is the perfect-match lookup half of C# `FindOrCreateTexture`; the
    /// create/overlap/view path (and synchronizing the returned texture's
    /// memory) is layered on next. When `range` is omitted, only a matching,
    /// never-remapped GPU virtual address is accepted -- matching by physical
    /// range (C# `CompareRange`) needs the GPU memory manager and is not yet implemented.
    #[must_use]
    pub fn find_matching_texture(
        &self,
        address: u64,
        info: &TextureInfo,
        flags: TextureSearchFlags,
        range: Option<&MultiRange>,
    ) -> Option<Arc<Texture<R>>> {
        let mut best: Option<Arc<Texture<R>>> = None;
        let mut best_sequence = 0;
        let mut best_view: Option<Arc<Texture<R>>> = None;
        let mut best_view_sequence = 0;

        self.textures
            .for_each_overlap_range(address, 1, |candidate| {
                let overlap = &candidate.texture;

                if overlap.is_disposed() {
                    return;
                }

                let exact = overlap.is_exact_match(info, flags) != TextureMatchQuality::NoMatch;
                let view_norm = !exact
                    && overlap.is_view()
                    && self.view_matches_normalized_info(overlap, address, info, flags);
                if !exact && !view_norm {
                    return;
                }

                if let Some(range) = range {
                    if !overlap.range_equals(range) {
                        return;
                    }
                } else if overlap.info().gpu_address != info.gpu_address
                    || overlap.changed_mapping()
                {
                    return;
                }

                let sequence = overlap.modified_sequence();
                if exact {
                    if best.is_none() || sequence > best_sequence {
                        best_sequence = sequence;
                        best = Some(Arc::clone(overlap));
                    }
                } else if best_view.is_none() || sequence > best_view_sequence {
                    best_view_sequence = sequence;
                    best_view = Some(Arc::clone(overlap));
                }
            });

        let mut best = best.or(best_view);

        if best.is_none() && info.target == Target::TextureBuffer {
            best = self.tbo_reuse.find_with_range(address, info, flags, range);
        }

        best
    }

    /// Returns `true` when `overlap` is an existing live view over a storage
    /// texture whose normalized view info (`create_info_for_level_view` /
    /// `FormatAlias`) matches `info` at physical base `address`.
    #[inline]
    fn view_matches_normalized_info(
        &self,
        overlap: &Arc<Texture<R>>,
        address: u64,
        info: &TextureInfo,
        flags: TextureSearchFlags,
    ) -> bool {
        if !overlap.is_view() || overlap.changed_mapping() {
            return false;
        }
        let oinfo = overlap.info();
        if oinfo.levels != info.levels
            || oinfo.get_layers() != info.get_layers()
            || oinfo.format_info.bytes_per_pixel != info.format_info.bytes_per_pixel
            || overlap.range().base_address() != address
        {
            return false;
        }
        let is_sampler = flags.contains(TextureSearchFlags::FOR_SAMPLER);
        let storage = overlap.storage_texture();
        let storage_info = storage.info();
        let caps = self.context.capabilities();
        let first_level = overlap.first_level();
        let first_layer = overlap.first_layer();
        let fmt_compat = super::texture_compatibility::view_format_compatible(
            &storage_info,
            info,
            caps,
            flags,
            storage.recompresses_astc(),
        );
        if fmt_compat < crate::image::TextureViewCompatibility::FormatAlias {
            return false;
        }
        if super::texture_compatibility::view_target_compatible(&storage_info, info, caps)
            < crate::image::TextureViewCompatibility::FormatAlias
        {
            return false;
        }
        if storage_info.target.is_multisample()
            && info.target.is_multisample()
            && (storage_info.samples_in_x != info.samples_in_x
                || storage_info.samples_in_y != info.samples_in_y)
        {
            return false;
        }
        if fmt_compat == crate::image::TextureViewCompatibility::Full
            && storage_info.format_info.format != info.format_info.format
            && !caps.supports_mismatching_view_format
        {
            return false;
        }
        if !super::texture_compatibility::view_layout_compatible(&storage_info, info, first_level) {
            return false;
        }
        if super::texture_compatibility::view_size_matches(
            &storage_info,
            info,
            is_sampler,
            first_level,
        ) < crate::image::TextureViewCompatibility::FormatAlias
        {
            return false;
        }
        if super::texture_compatibility::view_sub_images_in_bounds(
            &storage_info,
            info,
            first_layer,
            first_level,
        ) < crate::image::TextureViewCompatibility::FormatAlias
        {
            return false;
        }
        let aliased = fmt_compat == crate::image::TextureViewCompatibility::FormatAlias;
        let view_info = if !is_sampler {
            info.create_info_for_level_view(&storage_info, first_level, aliased)
        } else if aliased {
            info.create_info_with_format(storage_info.format_info)
        } else {
            *info
        };
        overlap.is_exact_match(&view_info, flags) != TextureMatchQuality::NoMatch
    }

    /// Fast exact-match cache lookup using the first physical page `address`
    /// and a lock-free GPU VA page-table generation check, completely bypassing
    /// per-page `MemoryManager::get_physical_regions` walks on ring-buffer TIC
    /// and sub-layer/sub-level view/alias RT hits (returns `None` on any miss
    /// or page-table change).
    #[must_use]
    pub fn find_matching_texture_fast(
        &self,
        address: u64,
        info: &TextureInfo,
        flags: TextureSearchFlags,
        memory_manager: &crate::memory::MemoryManager,
    ) -> Option<Arc<Texture<R>>> {
        const MAX_UNVERIFIED_CANDIDATES: usize = 4;
        let mut best: Option<Arc<Texture<R>>> = None;
        let mut best_sequence = 0;
        // Stack-allocated top-4 unverified candidates prioritized by
        // `(same_va, exact, modified_sequence)` so exact/view matches with
        // matching `gpu_address` are verified before unrelated aliases.
        let mut unverified_candidates: [Option<(bool, bool, i64, Arc<Texture<R>>)>;
            MAX_UNVERIFIED_CANDIDATES] = [const { None }; MAX_UNVERIFIED_CANDIDATES];
        let mut unverified_len = 0usize;

        self.textures
            .for_each_overlap_range(address, 1, |candidate| {
                let overlap = &candidate.texture;

                if overlap.is_disposed() {
                    return;
                }

                let exact = overlap.is_exact_match(info, flags) != TextureMatchQuality::NoMatch;
                let view_norm = !exact
                    && overlap.is_view()
                    && self.view_matches_normalized_info(overlap, address, info, flags);
                if !exact && !view_norm {
                    return;
                }

                let same_va = overlap.info().gpu_address == info.gpu_address;
                if !same_va
                    && (info.get_slices() > 1
                        || overlap.info().format_info.bytes_per_pixel
                            != info.format_info.bytes_per_pixel)
                {
                    return;
                }

                if overlap.is_va_mapping_unchanged_for_address(
                    memory_manager,
                    info.gpu_address,
                    address,
                ) {
                    let sequence = overlap.modified_sequence();
                    if best.is_none() || sequence > best_sequence {
                        best_sequence = sequence;
                        best = Some(Arc::clone(overlap));
                    }
                    return;
                }

                // Candidate matched by descriptor/view info at the same physical
                // base `address` but had no valid VA stamp yet (e.g. a live
                // sub-layer/sub-level view or secondary VA alias). Keep up to 4
                // best candidates (preferring matching `gpu_address`, exact match,
                // then newest `modified_sequence`) to verify and stamp for O(1)
                // hits on subsequent lookups.
                if !overlap.changed_mapping()
                    && info.gpu_address != 0
                    && overlap.range().base_address() == address
                {
                    let key = (same_va, exact, overlap.modified_sequence());
                    if unverified_len < MAX_UNVERIFIED_CANDIDATES {
                        unverified_candidates[unverified_len] =
                            Some((key.0, key.1, key.2, Arc::clone(overlap)));
                        unverified_len += 1;
                    } else if let Some((min_idx, min_key)) = unverified_candidates
                        .iter()
                        .enumerate()
                        .filter_map(|(i, c)| {
                            c.as_ref().map(|(sv, ex, seq, _)| (i, (*sv, *ex, *seq)))
                        })
                        .min_by_key(|&(_, k)| k)
                        && key > min_key
                    {
                        unverified_candidates[min_idx] =
                            Some((key.0, key.1, key.2, Arc::clone(overlap)));
                    }
                }
            });

        if best.is_none() && unverified_len > 0 {
            let slice = &mut unverified_candidates[..unverified_len];
            slice.sort_unstable_by(|a, b| {
                let ka = a.as_ref().map(|(sv, ex, seq, _)| (*sv, *ex, *seq));
                let kb = b.as_ref().map(|(sv, ex, seq, _)| (*sv, *ex, *seq));
                kb.cmp(&ka)
            });
            let mut cached_region: Option<(u64, (u64, u64, u64), MultiRange)> = None;
            for entry in slice.iter_mut() {
                let Some((cand_same_va, _, _, cand)) = entry.take() else {
                    continue;
                };
                let sz = cand.size();
                let max_unverified = if cand_same_va {
                    256 * 1024 * 1024
                } else {
                    64 * 1024 * 1024
                };
                if sz == 0 || sz > max_unverified {
                    continue;
                }
                let (map_stamp, range) = match &cached_region {
                    Some((cached_sz, stamp, range)) if *cached_sz == sz => (*stamp, range),
                    _ => {
                        let stamp = memory_manager.snapshot_va_mapping_stamp(info.gpu_address, sz);
                        let range = memory_manager.get_physical_regions(info.gpu_address, sz);
                        cached_region = Some((sz, stamp, range));
                        let (_, stamp, range) = cached_region.as_ref().unwrap();
                        (*stamp, range)
                    }
                };
                if cand.range_equals(range) {
                    if cand_same_va {
                        cand.note_mapping_verified();
                        cand.set_va_mapping_stamp(map_stamp);
                    } else {
                        cand.set_alias_va_mapping_stamp(info.gpu_address, map_stamp);
                    }
                    best = Some(cand);
                    break;
                }
            }
        }

        if best.is_none() && info.target == Target::TextureBuffer {
            best = self
                .tbo_reuse
                .find_fast(address, info, flags, memory_manager);
        }

        if let Some(ref texture) = best {
            // Descriptors in rotating pool slots are resolved again every time, so
            // this may be the only sign that the texture is in use.
            self.note_handed_out(texture);
        }
        best
    }

    /// Find an already-cached presentation texture at exact `address` matching
    /// `(width, height, is_linear, format)` regardless of minor `gob_blocks_in_y`
    /// or tail-padding differences between display-service descriptors and the
    /// 3D engine's render-target registers (e.g. Switch 2 `GSV` swapchains).
    ///
    /// Returns the most recently GPU-modified match (lifted and synchronized)
    /// without creating duplicate conflicting host images or evicting the active
    /// render target.
    pub fn find_present_texture(
        &mut self,
        address: u64,
        info: &TextureInfo,
    ) -> Option<Arc<Texture<R>>> {
        let mut best: Option<Arc<Texture<R>>> = None;
        let mut best_key: (bool, bool, i64) = (false, false, i64::MIN);

        self.textures
            .for_each_overlap_range(address, 1, |candidate| {
                let overlap = &candidate.texture;
                if overlap.is_disposed() {
                    return;
                }
                if overlap.range().base_address() != address {
                    return;
                }
                let oinfo = overlap.info();
                if oinfo.width != info.width
                    || oinfo.height != info.height
                    || oinfo.is_linear != info.is_linear
                    || oinfo.target != Target::Texture2D
                    || oinfo.depth_or_layers != 1
                    || oinfo.levels != 1
                    || oinfo.format_info.bytes_per_pixel != info.format_info.bytes_per_pixel
                {
                    return;
                }
                if super::texture_compatibility::format_matches(&oinfo, info, false, false)
                    == TextureMatchQuality::NoMatch
                {
                    return;
                }
                let gpu_mod = overlap.is_gpu_modified();
                let gob_exact = oinfo.gob_blocks_in_y == info.gob_blocks_in_y;
                let seq = overlap.modified_sequence();
                let key = (gpu_mod, gob_exact, seq);
                if best.is_none() || key > best_key {
                    best_key = key;
                    best = Some(Arc::clone(overlap));
                }
            });

        if let Some(existing) = best {
            existing.ensure_vram_resident(false);
            existing.synchronize_memory();
            self.lift(&existing);
            return Some(existing);
        }
        None
    }

    /// Hoisted once-per-direct-scan eviction maintenance: drains completed
    /// asynchronous eviction readbacks and runs a VRAM-pressure trim pass
    /// ahead of a batch of [`Self::find_or_create_texture_for_direct_scan`]
    /// calls, throttled to at most once per frame OR when
    /// `direct_scan_vram_alloc_bytes_unseen >= threshold` (`4 MiB` under
    /// critical VRAM pressure, `16 MiB` normally) OR on new spill growth.
    pub(crate) fn prepare_direct_scan_eviction(&mut self) {
        const DIRECT_SCAN_EVICT_ALLOC_THRESHOLD: u64 = 16 * 1024 * 1024;
        const DIRECT_SCAN_EVICT_ALLOC_THRESHOLD_CRITICAL: u64 = 4 * 1024 * 1024;
        let cur_frame = self.context.frame_number();
        let new_spill = self.context.renderer().vram_spill_bytes() > self.last_observed_spill_bytes;
        let threshold = if self.direct_scan_last_pressure_critical {
            DIRECT_SCAN_EVICT_ALLOC_THRESHOLD_CRITICAL
        } else {
            DIRECT_SCAN_EVICT_ALLOC_THRESHOLD
        };
        if !new_spill
            && self.direct_scan_last_evict_frame == cur_frame
            && self.direct_scan_vram_alloc_bytes_unseen < threshold
        {
            return;
        }
        self.evict_for_vram_pressure(0);
    }

    /// Flushes deferred per-batch direct-scan maintenance (reconciling
    /// `sampler_lru` once if any superseded placeholder was evicted during the
    /// batch) at the end of `TexturePool::scan_populated_direct_ref_inner`.
    pub(crate) fn finish_direct_scan_batch(&mut self) {
        if self.direct_scan_needs_purge_untracked {
            self.direct_scan_needs_purge_untracked = false;
            self.purge_untracked_entries();
        }
    }

    /// Phase 1 helper for two-phase parallel batch ASTC pre-decode in direct
    /// bindless scans: creates a cold non-overlapping sampler-owned ASTC
    /// `Texture<R>`, selects recompression and ASTC mip drop sequentially, and
    /// initializes + reprotects its write-tracking group ahead of Pass 2
    /// parallel guest-read + software ASTC decode.
    pub(crate) fn prepare_cold_astc_texture_for_direct_scan(
        &mut self,
        info: TextureInfo,
        size_info: ryujinx_graphics_texture::size_info::SizeInfo,
        texture_range: MultiRange,
    ) -> Arc<Texture<R>> {
        super::texture::flush_pending_async_evictions_overlapping(
            &self.physical_memory,
            &self.context,
            &texture_range,
        );
        let scale_mode =
            is_upscale_compatible_for_scale(&info, false, self.context.effective_res_scale());
        let texture = Texture::new(
            Arc::clone(&self.context),
            Arc::clone(&self.physical_memory),
            info,
            size_info,
            texture_range,
            scale_mode,
        );
        self.choose_recompression(&texture, &[]);
        texture.mark_sampler_owned();
        self.choose_astc_mip_drop(&texture, &[]);
        texture.initialize_group(false, false);
        texture.reprotect_before_initial_preconvert();
        texture
    }

    /// Phase 3 helper for two-phase parallel batch ASTC pre-decode in direct
    /// bindless scans: creates the host image, uploads pre-converted host
    /// bytes, and registers the texture in the index and sampler LRU.
    pub(crate) fn finish_cold_astc_texture_for_direct_scan(
        &mut self,
        texture: Arc<Texture<R>>,
        host_data: Vec<u8>,
    ) -> Arc<Texture<R>> {
        texture.create_default_host_texture();
        texture.mark_direct_bindless();
        texture.upload_preconverted_initial_data(host_data);
        count_sampler_resolve(true, &SAMPLER_RESOLVE_NEW);
        self.direct_scan_vram_alloc_bytes_unseen = self
            .direct_scan_vram_alloc_bytes_unseen
            .saturating_add(texture.cache_accounting_size());
        self.track_sampled_texture(&texture);
        self.add_to_index(&texture);
        self.note_handed_out(&texture);
        texture
    }

    /// Find a matching cached texture for `info` at `address`, or create one
    /// (reusing a compatible view over an overlapping storage texture when
    /// possible, and flushing incompatible GPU-modified overlaps to guest RAM).
    /// Mirrors C# `TextureCache.FindOrCreateTexture`.
    pub fn find_or_create_texture(
        &mut self,
        address: u64,
        info: TextureInfo,
        flags: TextureSearchFlags,
        range: Option<MultiRange>,
        layer_size: i32,
    ) -> Option<Arc<Texture<R>>> {
        let texture =
            self.find_or_create_texture_inner(address, info, flags, range, layer_size, false)?;
        self.note_handed_out(&texture);
        Some(texture)
    }

    /// Direct-bindless batch-scan variant of [`Self::find_or_create_texture`]:
    /// assumes the caller already ran `Self::prepare_direct_scan_eviction`
    /// once for this scan pass, avoiding per-slot retired-eviction drains and
    /// `evict_for_vram_pressure` checks while preserving range-specific async
    /// eviction flushes.
    pub fn find_or_create_texture_for_direct_scan(
        &mut self,
        address: u64,
        info: TextureInfo,
        flags: TextureSearchFlags,
        range: Option<MultiRange>,
        layer_size: i32,
    ) -> Option<Arc<Texture<R>>> {
        let texture =
            self.find_or_create_texture_inner(address, info, flags, range, layer_size, true)?;
        self.note_handed_out(&texture);
        Some(texture)
    }

    /// Stamp a texture as used when a lookup returns it. The caller may create more
    /// textures before it binds this one, and they must not evict it.
    #[inline]
    fn note_handed_out(&self, texture: &Texture<R>) {
        texture.touch_used_frame(self.context.frame_number());
    }

    fn find_or_create_texture_inner(
        &mut self,
        address: u64,
        info: TextureInfo,
        flags: TextureSearchFlags,
        range: Option<MultiRange>,
        layer_size: i32,
        batch_direct_scan: bool,
    ) -> Option<Arc<Texture<R>>> {
        if let Some(existing) = self.find_matching_texture(address, &info, flags, range.as_ref()) {
            count_sampler_resolve(
                flags.contains(TextureSearchFlags::FOR_SAMPLER),
                &SAMPLER_RESOLVE_MATCH,
            );
            // `range` was just read from the page table at `info.gpu_address`
            // and equals the texture's own, so an earlier unmap did not move it.
            // Callers then record a fresh stamp and skip this walk next time.
            // (Presentation lookups carry no GPU address.)
            if range.is_some()
                && info.gpu_address != 0
                && existing.info().gpu_address == info.gpu_address
            {
                existing.note_mapping_verified();
            }
            existing.clear_superseded();
            if flags.contains(TextureSearchFlags::DISCARD_DATA) {
                existing.discard_data();
                if existing.is_evicted_placeholder() {
                    existing.ensure_vram_resident(true);
                }
            } else if !(flags.contains(TextureSearchFlags::FOR_DIRECT_BINDLESS)
                && existing.is_evicted_placeholder())
            {
                existing.synchronize_memory();
                if existing.is_evicted_placeholder() {
                    existing.ensure_vram_resident(false);
                }
            }
            if !flags.contains(TextureSearchFlags::FOR_SAMPLER) {
                self.lift(&existing);
            }
            return Some(existing);
        }

        if flags.contains(TextureSearchFlags::NO_CREATE) {
            return None;
        }

        let size_info = info.calculate_size_info(layer_size);
        let texture_range =
            range.unwrap_or_else(|| MultiRange::single(address, size_info.total_size as u64));

        // Retire any in-flight asynchronous eviction readbacks overlapping this
        // physical range before uploading from guest memory or inspecting overlaps.
        if !batch_direct_scan {
            super::texture::drain_retired_eviction_buffers(&self.context);
        }
        super::texture::flush_pending_async_evictions_overlapping(
            &self.physical_memory,
            &self.context,
            &texture_range,
        );

        let scale_mode = is_upscale_compatible_for_scale(
            &info,
            flags.contains(TextureSearchFlags::WITH_UPSCALE),
            self.context.effective_res_scale(),
        );

        // Before looking for overlaps: a render target evicted here was written back,
        // so the new texture loads its content from guest memory. As an overlap it
        // would be the source of a copy instead, without a host texture to copy.
        if !batch_direct_scan {
            let upcoming_bytes = self.upcoming_target_bytes(
                &texture_range,
                flags.contains(TextureSearchFlags::FOR_SAMPLER),
                scale_mode,
            );
            self.evict_for_vram_pressure(upcoming_bytes);
        }

        let is_sampler = flags.contains(TextureSearchFlags::FOR_SAMPLER);
        let for_storage = flags.contains(TextureSearchFlags::FOR_STORAGE);
        let init_caps = TextureHostCaps {
            force_storage_usage: for_storage,
            force_unrestricted_mutable: false,
            prefer_system_memory: false,
        };
        let discard = flags.contains(TextureSearchFlags::DISCARD_DATA);
        let is_direct_bindless = flags.contains(TextureSearchFlags::FOR_DIRECT_BINDLESS);

        // Check overlapping cached textures for view compatibility, copy
        // dependencies, or flush needed before creating a fresh host texture.
        let overlaps = self.find_overlaps_and_purge(&texture_range);
        if !overlaps.is_empty() {
            use crate::image::TextureViewCompatibility;

            let caps = self.context.capabilities();
            let mut overlap_info: Vec<(TextureViewCompatibility, i32, i32)> =
                Vec::with_capacity(overlaps.len());
            let mut best_view: Option<(usize, i64)> = None;
            let mut copy_only_idx: Option<usize> = None;

            for (idx, overlap) in overlaps.iter().enumerate() {
                let (mut compat, first_layer, first_level) = overlap.is_view_compatible(
                    &info,
                    &texture_range,
                    is_sampler,
                    size_info.layer_size,
                    caps,
                    flags,
                );
                if compat >= TextureViewCompatibility::FormatAlias {
                    if overlap.is_view() {
                        compat = TextureViewCompatibility::CopyOnly;
                    } else {
                        let seq = overlap.modified_sequence();
                        if best_view.is_none_or(|(_, best_seq)| seq > best_seq) {
                            best_view = Some((idx, seq));
                        }
                    }
                }
                if compat == TextureViewCompatibility::CopyOnly && copy_only_idx.is_none() {
                    copy_only_idx = Some(idx);
                }
                overlap_info.push((compat, first_layer, first_level));
            }

            if let Some((best_idx, _)) = best_view {
                let storage = &overlaps[best_idx];
                let (compat, first_layer, first_level) = overlap_info[best_idx];
                let aliased = compat == TextureViewCompatibility::FormatAlias;
                let view_info = if !is_sampler {
                    info.create_info_for_level_view(&storage.info(), first_level, aliased)
                } else if aliased {
                    info.create_info_with_format(storage.info().format_info)
                } else {
                    info
                };

                if let Some(view) = storage.create_view(
                    view_info,
                    size_info.clone(),
                    texture_range.clone(),
                    first_layer,
                    first_level,
                ) {
                    let s_va = storage.info().gpu_address;
                    let s_size = storage.size();
                    let v_va = view.info().gpu_address;
                    let v_size = view.size();
                    if !storage.changed_mapping()
                        && v_size > 0
                        && s_size > 0
                        && v_va >= s_va
                        && v_va.saturating_sub(s_va).saturating_add(v_size) <= s_size
                        && (v_va >> 26) == (s_va >> 26)
                        && (v_va.saturating_add(v_size - 1) >> 26)
                            == (s_va.saturating_add(s_size - 1) >> 26)
                    {
                        if let Some(stamp) = storage.va_mapping_stamp() {
                            view.set_va_mapping_stamp(stamp);
                        }
                    }
                    let view_storage = view.storage_texture();
                    for (idx, overlap) in overlaps.iter().enumerate() {
                        if idx == best_idx {
                            continue;
                        }
                        let (o_compat, o_fl, o_flv) = overlap_info[idx];
                        if o_compat == TextureViewCompatibility::LayoutIncompatible {
                            if !overlap.is_view() && view.data_overlaps(overlap, o_compat) {
                                let _ = Texture::link_layout_incompatible_copy_dependencies(
                                    &view, overlap, false,
                                );
                            }
                        } else if o_compat > TextureViewCompatibility::LayoutIncompatible
                            && !Arc::ptr_eq(&overlap.storage_texture(), &view_storage)
                        {
                            overlap.synchronize_memory();
                            let _ = Texture::link_view_copy_dependency(
                                overlap, &view, o_fl, o_flv, true,
                            );
                        }
                    }
                    if discard {
                        view.discard_data();
                    } else {
                        view.synchronize_memory();
                    }
                    count_sampler_resolve(is_sampler, &SAMPLER_RESOLVE_VIEW);
                    if !is_sampler {
                        self.add_to_deletion_cache(&view);
                    }
                    self.add_to_index(&view);
                    self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
                    return Some(view);
                }
            }

            if let Some(copy_idx) = copy_only_idx {
                let overlap = &overlaps[copy_idx];
                let (_, first_layer, first_level) = overlap_info[copy_idx];

                let texture = Texture::new(
                    Arc::clone(&self.context),
                    Arc::clone(&self.physical_memory),
                    info,
                    size_info,
                    texture_range,
                    scale_mode,
                );
                self.choose_recompression(&texture, &overlaps);
                if is_sampler {
                    texture.mark_sampler_owned();
                }
                self.choose_astc_mip_drop(&texture, &overlaps);
                if for_storage {
                    texture.create_default_host_texture_with_caps(init_caps);
                } else {
                    texture.create_default_host_texture();
                }
                texture.initialize_group(false, false);
                if is_direct_bindless {
                    texture.mark_direct_bindless();
                }

                let update_from_cpu =
                    texture.width() > overlap.width() || texture.height() > overlap.height();
                if discard || !update_from_cpu {
                    texture.discard_data();
                } else {
                    texture.synchronize_memory();
                }

                overlap.synchronize_memory();
                let _ = Texture::link_view_copy_dependency(
                    overlap,
                    &texture,
                    first_layer,
                    first_level,
                    true,
                );

                for (idx, other) in overlaps.iter().enumerate() {
                    if idx == copy_idx {
                        continue;
                    }
                    let (o_compat, o_fl, o_flv) = overlap_info[idx];
                    if o_compat == TextureViewCompatibility::LayoutIncompatible {
                        if !other.is_view() && texture.data_overlaps(other, o_compat) {
                            let _ = Texture::link_layout_incompatible_copy_dependencies(
                                &texture, other, false,
                            );
                        }
                    } else if o_compat > TextureViewCompatibility::LayoutIncompatible {
                        other.synchronize_memory();
                        let _ =
                            Texture::link_view_copy_dependency(other, &texture, o_fl, o_flv, true);
                    }
                }

                count_sampler_resolve(is_sampler, &SAMPLER_RESOLVE_COPY);
                self.direct_scan_vram_alloc_bytes_unseen = self
                    .direct_scan_vram_alloc_bytes_unseen
                    .saturating_add(texture.cache_accounting_size());
                if is_sampler {
                    self.track_sampled_texture(&texture);
                } else {
                    self.add_to_deletion_cache(&texture);
                }
                self.add_to_index(&texture);
                self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
                return Some(texture);
            }

            // Create a new storage texture and link any reverse-compatible or
            // slice-copy-compatible overlapping textures (such as a GOB-aligned
            // render target overlapped by a cropped swapchain presentation buffer).
            let texture = Texture::new(
                Arc::clone(&self.context),
                Arc::clone(&self.physical_memory),
                info,
                size_info,
                texture_range,
                scale_mode,
            );
            self.choose_recompression(&texture, &overlaps);
            if is_sampler {
                texture.mark_sampler_owned();
            }
            self.choose_astc_mip_drop(&texture, &overlaps);
            if for_storage {
                texture.create_default_host_texture_with_caps(init_caps);
            } else {
                texture.create_default_host_texture();
            }
            texture.initialize_group(false, false);
            if is_direct_bindless {
                texture.mark_direct_bindless();
            }

            let caps = self.context.capabilities();
            let rev_info: Vec<(TextureViewCompatibility, i32, i32)> = overlaps
                .iter()
                .map(|overlap| {
                    texture.is_view_compatible(
                        &overlap.info(),
                        &overlap.range(),
                        true,
                        overlap.layer_size(),
                        caps,
                        TextureSearchFlags::NONE,
                    )
                })
                .collect();

            let full_cover_gpu_overlap = !discard
                && overlaps
                    .iter()
                    .zip(rev_info.iter())
                    .any(|(overlap, (rc, _, _))| {
                        *rc >= TextureViewCompatibility::LayoutIncompatible
                            && overlap.is_gpu_modified()
                            && !overlap.check_modified(false)
                            && overlap.width() >= texture.width()
                            && overlap.height() >= texture.height()
                            && overlap.info().levels >= texture.info().levels
                            && overlap.info().get_slices() >= texture.info().get_slices()
                    });

            const COLD_SUPERSEDED_RT_IDLE_FRAMES: u64 = 30;
            let is_direct_bindless_rt =
                is_direct_bindless && is_depth_or_float_rt_format(info.format_info.format);
            let mut set_data =
                is_sampler || overlaps.is_empty() || flags.contains(TextureSearchFlags::FOR_COPY);
            let mut to_evict: Vec<usize> = Vec::new();
            let mut to_clear_modified: Vec<usize> = Vec::new();
            let mut to_mark_superseded: Vec<usize> = Vec::new();
            let mut to_remove_from_pools: Vec<usize> = Vec::new();
            let (used_mib, budget_mib) = self.context.renderer().vram_usage_mib();
            let gpu_memory = caps.maximum_gpu_memory;
            let spilled = self.recent_spill_bytes();
            let is_small_gpu_6g = gpu_memory > 0 && gpu_memory <= SMALL_CARD_MAX_BYTES;
            let is_emergency = spilled > 0 || is_severe_pressure(used_mib, budget_mib);
            let is_large_gpu_8g = !is_small_gpu_6g
                && (gpu_memory >= 8 * 1024 * 1024 * 1024
                    || budget_mib >= LARGE_DISCRETE_VRAM_MIN_BUDGET_MIB);
            let pressure_pct = if is_large_gpu_8g { 88 } else { 75 };
            let high_vram_pressure = spilled > 0
                || (budget_mib > 0
                    && used_mib.saturating_mul(100) > budget_mib.saturating_mul(pressure_pct));
            let vram_over_80 =
                budget_mib > 0 && used_mib.saturating_mul(100) > budget_mib.saturating_mul(80);
            let vram_over_70 =
                budget_mib > 0 && used_mib.saturating_mul(100) > budget_mib.saturating_mul(70);
            let max_transient_aliases = if is_small_gpu_6g {
                4
            } else if is_large_gpu_8g {
                if high_vram_pressure || vram_over_70 {
                    16
                } else {
                    32
                }
            } else if high_vram_pressure {
                16
            } else {
                32
            };
            let allow_immediate_ph_evict = !is_large_gpu_8g || high_vram_pressure || vram_over_80;
            let min_overlap_evict_age = if spilled == 0 { 24 } else { 4 };
            let retain_transient_aliases = overlaps.len() <= max_transient_aliases;
            let cur_frame = self.context.frame_number();
            // Creating a texture that only reads guest memory proves nothing about others
            // there that shaders may still sample through a bound direct array, unless the
            // guest wrote to it.
            let is_written =
                discard || !(is_sampler || flags.contains(TextureSearchFlags::FOR_COPY));
            let replaces = |overlap: &Arc<Texture<R>>| {
                let storage = overlap.storage_texture();
                is_written
                    || storage.has_tracking_dirty_fast()
                    || !is_reachable(&storage, cur_frame)
            };
            let mut any_overlap_cpu_modified = false;
            let mut any_overlap_gpu_modified = false;
            let mut any_overlap_flush = false;
            for (idx, (overlap, &(rev_compat, _, _))) in
                overlaps.iter().zip(rev_info.iter()).enumerate()
            {
                if is_direct_bindless_rt {
                    any_overlap_gpu_modified |= overlap.is_gpu_modified();
                }
                if rev_compat > TextureViewCompatibility::LayoutIncompatible {
                    if is_direct_bindless_rt && !any_overlap_cpu_modified {
                        any_overlap_cpu_modified |= overlap.check_modified(false);
                    }
                    continue;
                }
                if !texture.data_overlaps(overlap, rev_compat) {
                    if is_direct_bindless_rt && !any_overlap_cpu_modified {
                        any_overlap_cpu_modified |= overlap.check_modified(false);
                    }
                    continue;
                }
                let overlap_in_cache = overlap.cache_node().is_some();
                let cpu_modified = overlap.check_modified(false);
                any_overlap_cpu_modified |= cpu_modified;
                // Its memory is being reused, so that bound direct arrays are no reason to
                // keep it.
                let unused_frames = cur_frame.saturating_sub(overlap.last_used_frame());
                let is_non_active_rt = !overlap.is_actively_bound()
                    && !overlap.is_buffer_texture()
                    && !overlap.is_sparse_virtual()
                    && (!overlap.is_sampler_owned()
                        || is_depth_or_float_rt_format(overlap.info().format_info.format));
                let is_cold_superseded_rt =
                    is_non_active_rt && unused_frames >= COLD_SUPERSEDED_RT_IDLE_FRAMES;
                if overlap_in_cache || !set_data {
                    let flush =
                        overlap_in_cache && !cpu_modified && overlap.always_flush_on_overlap();
                    any_overlap_flush |= flush;
                    set_data |= cpu_modified || flush;
                    if overlap_in_cache && !overlap.is_actively_bound() {
                        // Keep a working set of CPU-unmodified GPU-only
                        // transient pool aliases (e.g. shadow maps and G-buffer
                        // targets sharing one NVN2 alias heap) alive in the
                        // auto-delete cache so ping-ponging passes don't destroy
                        // and re-upload 64 MiB textures every frame. Never evict
                        // live/recent-frame aliases mid-frame (`age < 24` while
                        // non-spilling, `age < 4` under active spill), while
                        // unconditionally evicting cold (`age >= 30`) non-active RTs.
                        if cpu_modified
                            || flush
                            || is_cold_superseded_rt
                            || (!retain_transient_aliases && unused_frames >= min_overlap_evict_age)
                        {
                            to_evict.push(idx);
                        } else {
                            to_clear_modified.push(idx);
                        }
                    }
                }
                // Only genuinely idle (`age >= PLACEHOLDER_SUPERSEDED_IDLE_FRAMES`)
                // non-active RT overlaps NOT in `AutoDeleteCache` (pooled/orphan
                // `db=1` RTs) may be marked superseded on an RT or direct-bindless
                // depth/float RT creation — plus any cold (`age >= 30`) non-active
                // overlapping RT whose pool pin survives `to_evict`.
                if is_non_active_rt
                    && (is_cold_superseded_rt
                        || ((!is_sampler || is_direct_bindless_rt)
                            && !overlap_in_cache
                            && unused_frames >= PLACEHOLDER_SUPERSEDED_IDLE_FRAMES))
                {
                    to_mark_superseded.push(idx);
                }
                // Mirrors C# `TextureCache.FindOrCreateTexture` lines 1045-1057:
                // if an incompatible overlapping texture's memory was modified
                // by the CPU, that data belongs to the new texture and the old
                // texture should be removed from any texture pools.
                if cpu_modified && overlap.info().target != Target::TextureBuffer {
                    to_remove_from_pools.push(idx);
                }
            }

            // A newly created direct-bindless depth/float RT overlapping at
            // least one GPU-modified, CPU-clean texture gets its live contents
            // via GPU alias copy dependency linking rather than synchronous CPU
            // deswizzle/upload.
            if is_direct_bindless_rt
                && !overlaps.is_empty()
                && !any_overlap_cpu_modified
                && !any_overlap_flush
                && any_overlap_gpu_modified
            {
                set_data = false;
            }

            if discard || full_cover_gpu_overlap || !set_data {
                texture.discard_data();
            } else {
                let _flush_src =
                    super::texture::FlushSourceScope::enter(super::texture::FlushSource::Overlap);
                for &idx in &to_evict {
                    let overlap = &overlaps[idx];
                    if !overlap.check_modified(false) && overlap.always_flush_on_overlap() {
                        overlap.flush_if_modified();
                    }
                }
                texture.synchronize_memory();
            }

            let mut any_copied = false;
            let mut linked_indices: Vec<usize> = Vec::new();
            let copy_initial = !discard;
            for (idx, (overlap, &(rev_compat, fl, flv))) in
                overlaps.iter().zip(rev_info.iter()).enumerate()
            {
                if rev_compat > TextureViewCompatibility::LayoutIncompatible {
                    if copy_initial {
                        overlap.synchronize_memory();
                    }
                    any_copied |= Texture::link_view_copy_dependency_opt(
                        &texture,
                        overlap,
                        fl,
                        flv,
                        false,
                        copy_initial,
                    );
                } else if rev_compat == TextureViewCompatibility::LayoutIncompatible
                    && !overlap.is_view()
                    && texture.data_overlaps(overlap, rev_compat)
                {
                    let (linked, copied) = Texture::link_layout_incompatible_copy_dependencies_opt(
                        &texture,
                        overlap,
                        false,
                        copy_initial,
                    );
                    any_copied |= copied;
                    if linked {
                        linked_indices.push(idx);
                    }
                }
            }

            // Evict dead incompatible/unlinked overlaps from the auto-delete
            // cache so transient VRAM pools (e.g. reused render targets) do not
            // accumulate unboundedly in the overlap index (mirrors C#
            // `TextureCache.FindOrCreateTexture` lines 1030-1044). Only what the new
            // texture covers is dead, the rest still has to reach guest memory.
            let new_range = texture.range();
            for idx in to_evict {
                if linked_indices.contains(&idx) {
                    continue;
                }
                let overlap = &overlaps[idx];
                let flush_all = !overlap.check_modified(false) && overlap.always_flush_on_overlap();
                let (flush, flush_src) = if flush_all {
                    (true, super::texture::FlushSource::Overlap)
                } else {
                    // The storage of a view stays alive and is flushed on its own.
                    let is_dead = replaces(overlap) && overlap.note_overwritten(&new_range);
                    (
                        !is_dead && !overlap.is_view(),
                        super::texture::FlushSource::AutoDelete,
                    )
                };
                let _flush_src = super::texture::FlushSourceScope::enter(flush_src);
                if self.cache.remove(overlap, flush) {
                    self.remove_texture_from_cache(overlap);
                }
            }
            for idx in to_clear_modified {
                if linked_indices.contains(&idx) || !overlaps[idx].note_overwritten(&new_range) {
                    continue;
                }
                overlaps[idx].discard_gpu_modified();
                if cur_frame.saturating_sub(overlaps[idx].last_used_frame())
                    >= PLACEHOLDER_SUPERSEDED_IDLE_FRAMES
                    && replaces(&overlaps[idx])
                {
                    overlaps[idx].mark_superseded();
                }
            }
            let mut any_evicted_ph = false;
            for idx in to_mark_superseded {
                if linked_indices.contains(&idx) {
                    continue;
                }
                let storage = overlaps[idx].storage_texture();
                if storage.is_disposed()
                    || storage.is_actively_bound()
                    || storage.is_buffer_texture()
                    || storage.is_sparse_virtual()
                {
                    continue;
                }
                if storage.cache_node().is_none() {
                    self.track_pooled(&storage);
                }
                if !replaces(&storage) {
                    continue;
                }
                let superseded = storage.note_overwritten(&new_range);
                if superseded {
                    storage.discard_superseded_gpu_modified();
                    storage.mark_superseded();
                }
                // Shaders may still want the rest of one that is only replaced in part.
                let age = idle_frames(&storage, cur_frame, is_emergency || superseded);
                let cold_superseded = age >= COLD_SUPERSEDED_RT_IDLE_FRAMES;
                if (cold_superseded || (!retain_transient_aliases && allow_immediate_ph_evict))
                    && storage.is_direct_bindless_pinned()
                    && age >= PLACEHOLDER_SUPERSEDED_IDLE_FRAMES
                {
                    let freed = storage.evict_to_placeholder_with_policy(superseded, false);
                    if freed > 0 {
                        ANY_TEXTURE_EVICTION.store(true, AtomicOrdering::Release);
                        EVICTED_PLACEHOLDER.0.fetch_add(1, AtomicOrdering::Relaxed);
                        EVICTED_PLACEHOLDER
                            .1
                            .fetch_add(freed, AtomicOrdering::Relaxed);
                        any_evicted_ph = true;
                    }
                }
            }
            if any_evicted_ph {
                if batch_direct_scan {
                    self.direct_scan_needs_purge_untracked = true;
                } else {
                    self.purge_untracked_entries();
                }
            }
            for idx in to_remove_from_pools {
                if !linked_indices.contains(&idx) {
                    let overlap = &overlaps[idx];
                    if overlap.is_evicted_placeholder() {
                        overlap.discard_data();
                        let _ = overlap.with_group(TextureGroup::reprotect_all);
                    }
                    overlap.remove_from_pools();
                }
            }

            if !discard && set_data && full_cover_gpu_overlap && !any_copied {
                texture.synchronize_full();
            }

            count_sampler_resolve(is_sampler, &SAMPLER_RESOLVE_NEW);
            self.direct_scan_vram_alloc_bytes_unseen = self
                .direct_scan_vram_alloc_bytes_unseen
                .saturating_add(texture.cache_accounting_size());
            if is_sampler {
                self.track_sampled_texture(&texture);
            } else {
                self.add_to_deletion_cache(&texture);
            }
            self.add_to_index(&texture);
            self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
            return Some(texture);
        }

        let texture = Texture::new(
            Arc::clone(&self.context),
            Arc::clone(&self.physical_memory),
            info,
            size_info,
            texture_range,
            scale_mode,
        );
        self.choose_recompression(&texture, &[]);
        if is_sampler {
            texture.mark_sampler_owned();
        }
        self.choose_astc_mip_drop(&texture, &[]);
        if for_storage {
            texture.create_default_host_texture_with_caps(init_caps);
        } else {
            texture.create_default_host_texture();
        }
        texture.initialize_group(false, false);
        if is_direct_bindless {
            texture.mark_direct_bindless();
        }

        if discard {
            texture.discard_data();
        } else {
            texture.synchronize_memory();
        }

        // Sampler textures are owned by the texture pool (with bounded VRAM
        // pressure tracking for non-bindless stale textures); all others by the
        // automatic-deletion cache.
        count_sampler_resolve(is_sampler, &SAMPLER_RESOLVE_NEW);
        self.direct_scan_vram_alloc_bytes_unseen = self
            .direct_scan_vram_alloc_bytes_unseen
            .saturating_add(texture.cache_accounting_size());
        if is_sampler {
            self.track_sampled_texture(&texture);
        } else {
            self.add_to_deletion_cache(&texture);
            self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
        }
        self.add_to_index(&texture);

        Some(texture)
    }

    /// Returns `true` if any live cached texture overlaps `range`.
    #[must_use]
    pub fn has_overlap_range_multi(&self, range: &MultiRange) -> bool {
        let mut found = false;
        self.textures.for_each_overlap_multi(range, |cached| {
            if !cached.texture.is_disposed() {
                found = true;
            }
        });
        found
    }

    /// Returns `true` if any live cached texture overlaps `[address, address + size)`.
    #[must_use]
    pub fn has_overlap_range(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let mut found = false;
        self.textures
            .for_each_overlap_range(address, size, |cached| {
                if !cached.texture.is_disposed() && !cached.texture.is_buffer_texture() {
                    found = true;
                }
            });
        found
    }

    /// Whether a live cached texture that overlaps `[address, address + size)` has other
    /// host storage than `texture`, and thus its own copy of the data.
    #[must_use]
    pub fn has_overlap_beside(&self, texture: &Arc<Texture<R>>, address: u64, size: u64) -> bool {
        let storage = texture.storage_texture();
        let mut found = false;
        self.textures
            .for_each_overlap_range(address, size, |cached| {
                found |= !cached.texture.is_disposed()
                    && !Arc::ptr_eq(&cached.texture.storage_texture(), &storage);
            });
        found
    }

    /// Flush GPU-modified textures overlapping `[address, address + size)` back
    /// to guest memory (used before DMA reads from guest memory).
    pub fn flush_overlapping_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        super::texture::flush_pending_async_evictions_for_range(
            &self.physical_memory,
            &self.context,
            address,
            size,
        );
        let _flush_src =
            super::texture::FlushSourceScope::enter(super::texture::FlushSource::DmaOverlap);
        self.textures
            .for_each_overlap_range(address, size, |cached| {
                if !cached.texture.is_disposed() && cached.texture.is_gpu_modified() {
                    let storage = cached.texture.storage_texture();
                    if !storage.is_disposed() {
                        storage.flush_if_modified();
                    }
                }
            });
    }

    /// Flush ONLY GPU-modified textures that *partially* overlap
    /// `[address, address + size)` (extending outside the overwritten region),
    /// skipping any texture completely enclosed within `[address, address + size)`
    /// because all of its texels are about to be overwritten and invalidated.
    pub fn flush_partially_overlapping_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        super::texture::flush_pending_async_evictions_for_range(
            &self.physical_memory,
            &self.context,
            address,
            size,
        );
        let _flush_src =
            super::texture::FlushSourceScope::enter(super::texture::FlushSource::DmaPartial);
        let write_end = address.saturating_add(size);
        self.textures
            .for_each_overlap_range(address, size, |cached| {
                if cached.texture.is_disposed() || !cached.texture.is_gpu_modified() {
                    return;
                }
                let range = cached.texture.range();
                let mut fully_enclosed = range.count() > 0;
                for i in 0..range.count() {
                    let sub = range.get_sub_range(i);
                    let sub_start = ryujinx_memory::range::AddressRange::address(&sub);
                    let sub_end =
                        sub_start.saturating_add(ryujinx_memory::range::AddressRange::size(&sub));
                    if sub_start < address || sub_end > write_end {
                        fully_enclosed = false;
                        break;
                    }
                }
                if !fully_enclosed {
                    let storage = cached.texture.storage_texture();
                    if !storage.is_disposed() {
                        storage.flush_if_modified();
                    }
                }
            });
    }

    /// Mark cached textures overlapping `[address, address + size)` dirty so
    /// their next GPU use re-uploads modified guest memory (used after DMA/I2M
    /// writes into guest memory).
    pub fn invalidate_overlapping_range(&self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        self.textures
            .for_each_overlap_range(address, size, |cached| {
                if cached.texture.is_disposed() {
                    return;
                }
                // Clear GPU-modified flags so `TextureGroup::synchronize_memory_range`
                // does not discard the fresh guest-memory writes (e.g. a partial DMA/I2M
                // sub-rect update following an earlier full DMA upload that marked the
                // texture GPU-modified).
                let is_known = !cached.texture.is_gpu_modified()
                    && cached.texture.note_guest_write(address, size);
                cached.texture.discard_gpu_modified();
                cached.texture.with_group(if is_known {
                    TextureGroup::signal_parts_dirty
                } else {
                    TextureGroup::signal_all_dirty
                });
            });
    }

    /// Find an existing uncompressed 2D cached texture at `gpu_va` matching
    /// DMA / Inline-to-Memory layout parameters. Returns `None` if no match
    /// exists or multiple ambiguous textures overlap.
    ///
    /// Mirrors C# `TextureCache.FindTexture(MemoryManager, ulong, int, int, int, int, int, bool, int, int)`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn find_texture_for_dma(
        &self,
        memory_manager: &crate::memory::MemoryManager,
        gpu_va: u64,
        bpp: i32,
        stride: i32,
        height: i32,
        x_count: i32,
        y_count: i32,
        linear: bool,
        gob_blocks_in_y: i32,
        gob_blocks_in_z: i32,
    ) -> Option<Arc<Texture<R>>> {
        let address = memory_manager.translate(gpu_va);
        if address == crate::memory::PTE_UNMAPPED {
            return None;
        }

        let layout = DmaLayout {
            bpp,
            stride,
            height,
            x_count,
            y_count,
            linear,
            gob_blocks_in_y,
            gob_blocks_in_z,
        };
        let mut matched = DmaMatch::Missing;
        self.textures
            .for_each_overlap_range(address, 1, |candidate| {
                let tex = &candidate.texture;
                if !tex.is_disposed() && layout.is_whole_texture(tex, address) {
                    matched.add(tex, 0, Arc::ptr_eq);
                }
            });

        let DmaMatch::Unique(tex, _) = matched else {
            return None;
        };
        self.note_handed_out(&tex);
        Some(tex)
    }

    /// Like [`Self::find_texture_for_dma`], but for a copy whose data is only uploaded to
    /// the host texture. That may then also be compressed, or one level of a texture
    /// with several, as long as the copy covers all of that level. `height` and `y_count`
    /// are rows of blocks for a compressed texture.
    ///
    /// Returns the level along with the texture. One that has no other data is preferred.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn find_texture_for_dma_upload(
        &self,
        memory_manager: &crate::memory::MemoryManager,
        gpu_va: u64,
        bpp: i32,
        stride: i32,
        height: i32,
        x_count: i32,
        y_count: i32,
        linear: bool,
        gob_blocks_in_y: i32,
        gob_blocks_in_z: i32,
    ) -> Option<(Arc<Texture<R>>, i32)> {
        let address = memory_manager.translate(gpu_va);
        if address == crate::memory::PTE_UNMAPPED {
            return None;
        }

        let layout = DmaLayout {
            bpp,
            stride,
            height,
            x_count,
            y_count,
            linear,
            gob_blocks_in_y,
            gob_blocks_in_z,
        };
        let mut whole = DmaMatch::Missing;
        let mut part = DmaMatch::Missing;
        self.textures
            .for_each_overlap_range(address, 1, |candidate| {
                let tex = &candidate.texture;
                if tex.is_disposed() {
                    return;
                }
                if layout.is_whole_texture(tex, address) {
                    whole.add(tex, 0, Arc::ptr_eq);
                } else if let Some(level) = self.find_dma_level(tex, address, &layout) {
                    // Views of the same storage get the data either way.
                    part.add(tex, level, |a, b| {
                        Arc::ptr_eq(&a.storage_texture(), &b.storage_texture())
                    });
                }
            });

        let matched = if matches!(whole, DmaMatch::Missing) {
            part
        } else {
            whole
        };
        let DmaMatch::Unique(tex, level) = matched else {
            return None;
        };
        self.note_handed_out(&tex);
        Some((tex, level))
    }

    /// The level that starts at the physical `address` of `tex`, a compressed texture or
    /// one with several levels, if a copy with `layout` overwrites all of it.
    ///
    /// Leaves out textures that cannot be flushed to guest memory, which the copy does
    /// not write to, and those whose host texture has another size or layout.
    fn find_dma_level(&self, tex: &Texture<R>, address: u64, layout: &DmaLayout) -> Option<i32> {
        let info = tex.info();
        let format = info.format_info;
        if (info.levels == 1 && !format.is_compressed())
            || info.get_slices() != 1
            || !matches!(info.target, Target::Texture2D | Target::Texture2DArray)
            || info.samples_in_x > 1
            || info.samples_in_y > 1
            || info.gob_blocks_in_tile_x > 1
            || format.format.is_depth_or_stencil()
            || tex.is_sparse_virtual()
            || (tex.scale_factor() - 1.0).abs() > f32::EPSILON
            || !can_texture_flush(&info, self.context.capabilities(), tex.recompresses_astc())
        {
            return None;
        }

        let level = tex.level_at(address)?;
        let block_height = i32::from(format.block_height);
        let level_width = (info.width >> level).max(1);
        let level_height = (info.height >> level).max(1);
        let blocks_x = div_round_up_i32(level_width, i32::from(format.block_width));
        let blocks_y = div_round_up_i32(level_height, block_height);
        if layout.x_count.checked_mul(layout.bpp)
            != Some(blocks_x * i32::from(format.bytes_per_pixel))
            || layout.y_count != blocks_y
            || layout.height != blocks_y
        {
            return None;
        }

        let is_match = if layout.linear {
            info.is_linear && info.stride == layout.stride
        } else {
            let gob_blocks = get_mip_gob_block_sizes(
                level_height,
                1,
                block_height,
                info.gob_blocks_in_y,
                info.gob_blocks_in_z,
                level,
            );
            !info.is_linear && gob_blocks == (layout.gob_blocks_in_y, layout.gob_blocks_in_z)
        };
        is_match.then_some(level)
    }

    /// Find the uncompressed color texture with a layer and level that starts at `gpu_va`,
    /// has the same memory layout as the surface of a DMA copy, and contains all of
    /// `rect`. Returns that layer and level along with the texture.
    ///
    /// Leaves out scaled textures. Returns `None` if textures that do not share their
    /// host storage match, as it is unknown which one the guest is going to use.
    #[must_use]
    pub fn find_texture_for_dma_subrect(
        &self,
        memory_manager: &crate::memory::MemoryManager,
        gpu_va: u64,
        rect: &DmaSubrect,
    ) -> Option<(Arc<Texture<R>>, i32, i32)> {
        let address = memory_manager.translate(gpu_va);
        if address == crate::memory::PTE_UNMAPPED {
            return None;
        }

        let mut matched = DmaMatch::Missing;
        self.textures
            .for_each_overlap_range(address, 1, |candidate| {
                let tex = &candidate.texture;
                if tex.is_disposed() {
                    return;
                }
                if let Some((_, level)) = Self::find_dma_slice(tex, address, rect) {
                    matched.add(tex, level, |a, b| {
                        Arc::ptr_eq(&a.storage_texture(), &b.storage_texture())
                    });
                }
            });

        let DmaMatch::Unique(tex, level) = matched else {
            return None;
        };
        let (layer, _) = tex.layer_level_at(address)?;
        self.note_handed_out(&tex);
        Some((tex, layer, level))
    }

    /// The layer and level that start at the physical `address` of `tex`, if they have the
    /// layout of the surface that `rect` is a part of.
    fn find_dma_slice(tex: &Texture<R>, address: u64, rect: &DmaSubrect) -> Option<(i32, i32)> {
        /// Bytes per row of a GOB.
        const GOB_STRIDE: i32 = 64;

        let info = tex.info();
        let format = info.format_info;
        if info.is_linear
            || !matches!(
                info.target,
                Target::Texture2D | Target::Texture2DArray | Target::Cubemap | Target::CubemapArray
            )
            || info.samples_in_x > 1
            || info.samples_in_y > 1
            || info.gob_blocks_in_tile_x > 1
            || format.is_compressed()
            || format.format.is_depth_or_stencil()
            || tex.is_sparse_virtual()
            || (tex.scale_factor() - 1.0).abs() > f32::EPSILON
        {
            return None;
        }

        let (layer, level) = tex.layer_level_at(address)?;
        let level_width = (info.width >> level).max(1) * i32::from(format.bytes_per_pixel);
        let level_height = (info.height >> level).max(1);
        let gob_blocks = get_mip_gob_block_sizes(
            level_height,
            1,
            i32::from(format.block_height),
            info.gob_blocks_in_y,
            info.gob_blocks_in_z,
            level,
        );
        // Texels are at the same place in memory if both have equally many GOBs per row,
        // whatever the exact widths are.
        let is_same_layout = div_round_up_i32(level_width, GOB_STRIDE)
            == div_round_up_i32(rect.surface_width, GOB_STRIDE)
            && gob_blocks == (rect.gob_blocks_in_y, rect.gob_blocks_in_z);
        let is_inside = rect.x >= 0
            && rect.y >= 0
            && rect.width > 0
            && rect.height > 0
            && rect.x <= level_width - rect.width
            && rect.y <= level_height - rect.height;
        (is_same_layout && is_inside).then_some((layer, level))
    }

    /// Find or create a 2D texture at `gpu_va` for a GPU-side DMA copy target.
    ///
    /// Mirrors C# `TextureCache.FindOrCreateTexture(MemoryManager, FormatInfo, ulong, int, int, int, bool, int, int)`.
    #[allow(clippy::too_many_arguments)]
    pub fn find_or_create_texture_for_dma(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        format_info: FormatInfo,
        gpu_va: u64,
        width: i32,
        height: i32,
        stride: i32,
        linear: bool,
        gob_blocks_in_y: i32,
        gob_blocks_in_z: i32,
    ) -> Option<Arc<Texture<R>>> {
        let address = memory_manager.translate(gpu_va);
        if address == crate::memory::PTE_UNMAPPED {
            return None;
        }
        let info = TextureInfo {
            gpu_address: gpu_va,
            width,
            height,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride,
            is_linear: linear,
            gob_blocks_in_y,
            gob_blocks_in_z,
            gob_blocks_in_tile_x: 1,
            ampere_gob: self.context.is_ampere(),
            target: Target::Texture2D,
            format_info,
            ..TextureInfo::default()
        };
        let size_info = info.calculate_size_info(0);
        let map_stamp =
            memory_manager.snapshot_va_mapping_stamp(gpu_va, size_info.total_size as u64);
        let range = memory_manager.get_physical_regions(gpu_va, size_info.total_size as u64);
        let tex = self.find_or_create_texture(
            address,
            info,
            TextureSearchFlags::FOR_COPY | TextureSearchFlags::DISCARD_DATA,
            Some(range),
            0,
        )?;
        if tex.info().gpu_address == gpu_va && !tex.changed_mapping() {
            tex.set_va_mapping_stamp(map_stamp);
        }
        Some(tex)
    }

    /// Whether the parent GPU context is running Switch 2 Ampere (`GA10B`) classes.
    #[must_use]
    pub fn is_ampere(&self) -> bool {
        self.context.is_ampere()
    }

    /// Find or create a texture for a 2D-engine copy (blit) operation.
    ///
    /// Builds a [`TextureInfo`] from the 2D-engine [`TwodTexture`] copy
    /// descriptor -- the width is resolved through the GOB-minimum-width
    /// heuristic (`get_minimum_width_in_gob`) from the
    /// [`size_hint_width`](CopyTextureParams::size_hint_width) -- maps the copy
    /// flags, delegates to the core
    /// [`find_or_create_texture`](Self::find_or_create_texture), and
    /// synchronizes the returned texture's guest memory.
    ///
    /// Mirrors the C# `TextureCache.FindOrCreateTexture(memoryManager,
    /// TwodTexture copyTexture, ulong offset, FormatInfo, bool depthAlias,
    /// bool shouldCreate, bool preferScaling, Size sizeHint)` overload (the
    /// boolean/format arguments are bundled into [`CopyTextureParams`]). Only
    /// the hint's width is consumed, since the core lookup takes no size hint.
    pub fn find_or_create_texture_for_copy(
        &mut self,
        memory_manager: &crate::memory::MemoryManager,
        copy_texture: &TwodTexture,
        params: CopyTextureParams,
    ) -> Option<Arc<Texture<R>>> {
        let gob_blocks_in_y = copy_texture.memory_layout.unpack_gob_blocks_in_y() as i32;
        let gob_blocks_in_z = copy_texture.memory_layout.unpack_gob_blocks_in_z() as i32;
        let is_linear = bool::from(copy_texture.linear_layout);
        let bpp = i32::from(params.format_info.bytes_per_pixel);

        let width = if is_linear {
            copy_texture.stride / bpp
        } else {
            copy_texture.width
        };

        let info = TextureInfo {
            gpu_address: copy_texture.address.pack().wrapping_add(params.offset),
            width: get_minimum_width_in_gob(width, params.size_hint_width, bpp, is_linear),
            height: copy_texture.height,
            depth_or_layers: copy_texture.depth,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: copy_texture.stride,
            is_linear,
            gob_blocks_in_y,
            gob_blocks_in_z,
            gob_blocks_in_tile_x: 1,
            ampere_gob: self.context.is_ampere(),
            target: Target::Texture2D,
            format_info: params.format_info,
            ..TextureInfo::default()
        };

        let mut flags = TextureSearchFlags::FOR_COPY;
        if params.depth_alias {
            flags |= TextureSearchFlags::DEPTH_ALIAS;
        }
        if params.prefer_scaling {
            flags |= TextureSearchFlags::WITH_UPSCALE;
        }
        if !params.should_create {
            flags |= TextureSearchFlags::NO_CREATE;
        }
        if params.discard_data {
            flags |= TextureSearchFlags::DISCARD_DATA;
        }

        let cpu_va = memory_manager.translate(info.gpu_address);
        if cpu_va == crate::memory::PTE_UNMAPPED {
            return None;
        }
        let size_info = info.calculate_size_info(0);
        let map_stamp =
            memory_manager.snapshot_va_mapping_stamp(info.gpu_address, size_info.total_size as u64);
        let range =
            memory_manager.get_physical_regions(info.gpu_address, size_info.total_size as u64);

        let texture = self.find_or_create_texture(cpu_va, info, flags, Some(range), 0)?;
        if texture.info().gpu_address == info.gpu_address && !texture.changed_mapping() {
            texture.set_va_mapping_stamp(map_stamp);
        }
        if !params.skip_sync {
            texture.synchronize_memory();
        }
        Some(texture)
    }

    /// Find an already-cached single-level, single-layer uncompressed color 2D
    /// texture at `copy_texture.address + offset` whose memory layout,
    /// dimensions, and `bytes_per_pixel` match `format_info` even when the
    /// format differs (e.g. `R8G8B8A8Srgb` or `R11G11B10Float` copied bitwise
    /// via the 2D engine as raw `R8G8B8A8Unorm`).
    ///
    /// Keeping raw bitwise 2D copies on the GPU via `vkCmdCopyImage` avoids
    /// synchronous CPU readback stalls and multi-gigabyte re-uploads.
    #[must_use]
    pub fn find_same_bpp_texture_for_copy(
        &self,
        memory_manager: &crate::memory::MemoryManager,
        copy_texture: &TwodTexture,
        offset: u64,
        format_info: FormatInfo,
        size_hint_width: i32,
        skip_sync: bool,
    ) -> Option<Arc<Texture<R>>> {
        if format_info.is_compressed() || format_info.format.is_depth_or_stencil() {
            return None;
        }
        let gpu_va = copy_texture.address.pack().wrapping_add(offset);
        let cpu_va = memory_manager.translate(gpu_va);
        if cpu_va == crate::memory::PTE_UNMAPPED {
            return None;
        }
        let gob_y = copy_texture.memory_layout.unpack_gob_blocks_in_y() as i32;
        let gob_z = copy_texture.memory_layout.unpack_gob_blocks_in_z() as i32;
        let is_linear = bool::from(copy_texture.linear_layout);
        let bpp = i32::from(format_info.bytes_per_pixel);
        let raw_w = if is_linear {
            copy_texture.stride / bpp.max(1)
        } else {
            copy_texture.width
        };
        let want_w = get_minimum_width_in_gob(raw_w, size_hint_width, bpp, is_linear);
        let want_h = copy_texture.height;

        let mut best: Option<Arc<Texture<R>>> = None;
        let mut best_key: (bool, i64) = (false, i64::MIN);
        self.textures
            .for_each_overlap_range(cpu_va, 1, |candidate| {
                let tex = &candidate.texture;
                if tex.is_disposed() {
                    return;
                }
                if tex.range().base_address() != cpu_va {
                    return;
                }
                let info = tex.info();
                if info.target != Target::Texture2D
                    || info.levels < 1
                    || info.get_slices() != 1
                    || info.samples() != 1
                    || info.is_linear != is_linear
                    || info.width != want_w
                    || info.height != want_h
                    || info.format_info.is_compressed()
                    || info.format_info.format.is_depth_or_stencil()
                    || info.format_info.bytes_per_pixel != format_info.bytes_per_pixel
                {
                    return;
                }
                if is_linear {
                    if info.stride != copy_texture.stride {
                        return;
                    }
                } else if info.gob_blocks_in_y != gob_y || info.gob_blocks_in_z != gob_z {
                    return;
                }
                let gpu_mod = tex.is_gpu_modified();
                let seq = tex.modified_sequence();
                let key = (gpu_mod, seq);
                if best.is_none() || key > best_key {
                    best_key = key;
                    best = Some(Arc::clone(tex));
                }
            });

        if let Some(ref tex) = best {
            self.note_handed_out(tex);
            if !skip_sync {
                tex.synchronize_memory();
            }
        }
        best
    }

    /// Remove a texture from the range index (not from the deletion cache).
    /// Mirrors C# `TextureCache.RemoveTextureFromCache`.
    pub fn remove_texture_from_cache(&mut self, texture: &Arc<Texture<R>>) -> bool {
        if texture.is_sparse_virtual() {
            let before = self.sparse_textures.len();
            self.sparse_textures.retain(|entry| {
                entry
                    .texture
                    .upgrade()
                    .is_some_and(|t| !t.is_disposed() && !Arc::ptr_eq(&t, texture))
            });
            let removed = self.sparse_textures.len() != before;
            if removed {
                self.rebuild_sparse_l0_slots(None);
            }
            return removed;
        }
        let range = texture.range();
        let is_standalone_tbo = texture.is_buffer_texture() && !texture.is_view();
        let is_large_bl = !texture.info().is_linear && Self::range_byte_size(&range) >= 1024 * 1024;
        let key = CachedTexture {
            texture: Arc::clone(texture),
            range,
        };
        let removed = self.textures.remove(&key);
        if removed && !is_standalone_tbo {
            self.bump_generation_for_range(&key.range);
            if is_large_bl {
                self.large_bl_gen = self.large_bl_gen.wrapping_add(1);
            }
            if !texture.is_disposed() {
                self.rt_cache_gen = self.rt_cache_gen.wrapping_add(1);
            }
        }
        removed
    }
}

/// [`is_upscale_compatible_for_scale`] for a resolution scale above native.
#[must_use]
pub(crate) fn is_upscale_compatible(info: &TextureInfo, with_upscale: bool) -> TextureScaleMode {
    is_upscale_compatible_for_scale(info, with_upscale, 2.0)
}

/// Classify a texture's eligibility for being scaled by `res_scale` from its info. Only
/// uncompressed 2D targets can scale at all; among those,
/// [`upscale_safe_mode_for_scale`] filters out cases where scaling is wasteful or
/// harmful. Mirrors C# `TextureCache.IsUpscaleCompatible`.
#[must_use]
pub(crate) fn is_upscale_compatible_for_scale(
    info: &TextureInfo,
    with_upscale: bool,
    res_scale: f32,
) -> TextureScaleMode {
    if matches!(
        info.target,
        Target::Texture2D | Target::Texture2DArray | Target::Texture2DMultisample
    ) && !info.format_info.is_compressed()
    {
        if upscale_safe_mode_for_scale(info, with_upscale, res_scale) {
            if with_upscale {
                TextureScaleMode::Scaled
            } else {
                TextureScaleMode::Eligible
            }
        } else {
            TextureScaleMode::Undesired
        }
    } else {
        TextureScaleMode::Blacklisted
    }
}

/// [`upscale_safe_mode_for_scale`] for a resolution scale above native.
#[must_use]
pub(crate) fn upscale_safe_mode(info: &TextureInfo) -> bool {
    upscale_safe_mode_for_scale(info, false, 2.0)
}

/// Whether a target has at least 16 million pixels, which includes everything from
/// 4096x4096 up and takes 61 MiB or more at 4 bytes per pixel.
///
/// Deep mip pyramids do not count, see [`has_scalable_levels`].
fn is_huge_target(info: &TextureInfo) -> bool {
    let width = u64::try_from(info.width).unwrap_or(0);
    let height = u64::try_from(info.height).unwrap_or(0);
    width * height >= 16_000_000 && has_scalable_levels(info)
}

/// Whether a render target can be scaled below native resolution along with its levels.
///
/// Reduction pyramids cannot. A scaled one has fewer levels than the game expects, those
/// that remain do not match the size that shaders compute for them, and it may exist next
/// to the unscaled one for a while. Four or more levels are only fine if even the last
/// one is as large as an ordinary render target, and if none has to be rounded: levels of
/// 8192x8192 to 512x512 become 6144x6144 to 384x384 at 0.75x.
const fn has_scalable_levels(info: &TextureInfo) -> bool {
    /// Smallest width and height of the last level.
    const MIN_LAST_LEVEL_SIZE: i32 = 512;
    /// Resolution scales below native usually are multiples of a quarter.
    const SCALE_DENOMINATOR: i32 = 4;

    if info.levels <= 3 {
        return true;
    }
    if info.levels > 16 {
        return false;
    }
    let last_level = info.levels - 1;
    let multiple = SCALE_DENOMINATOR << last_level;
    info.width >> last_level >= MIN_LAST_LEVEL_SIZE
        && info.height >> last_level >= MIN_LAST_LEVEL_SIZE
        && info.width % multiple == 0
        && info.height % multiple == 0
}

/// Whether scaling a texture by `res_scale` is "safe" -- i.e. it is unlikely to be a
/// game texture, atlas, LUT, or blur/bloom target that would look worse or waste
/// resources when scaled. Mirrors C# `TextureCache.UpscaleSafeMode`.
#[must_use]
pub(crate) fn upscale_safe_mode_for_scale(
    info: &TextureInfo,
    with_upscale: bool,
    res_scale: f32,
) -> bool {
    // Below native resolution, huge render targets are worth scaling whatever their
    // shape: 6144x6144 RGBA8 takes 144 MiB, or 81 MiB at 0.75x.
    if with_upscale && res_scale < 1.0 && is_huge_target(info) {
        return true;
    }

    // Textures with more than 3 levels are likely game textures, not render
    // targets.
    if info.levels > 3 {
        return false;
    }

    // Discount very small textures.
    if info.width < 8 || info.height < 8 {
        return false;
    }

    let alignment_bytes = if info.is_linear {
        STRIDE_ALIGNMENT
    } else {
        GOB_ALIGNMENT
    } as i32;
    let width_alignment = alignment_bytes / i32::from(info.format_info.bytes_per_pixel);

    let possibly_square =
        align_up_i32(info.width, width_alignment) == align_up_i32(info.height, width_alignment);

    if possibly_square {
        if !(info.format_info.format.is_depth_or_stencil() || info.format_info.components == 1) {
            // Discount square textures that aren't depth-stencil-like (game
            // textures, cubemap faces, 3D LUTs, atlases). Align both dimensions
            // to remove stride-alignment uncertainty.
            return false;
        }
        if res_scale >= 1.0 && info.width >= 2048 && info.height >= 2048 {
            // Large square depth/shadow maps and 1-channel height/terrain maps
            // (e.g. 2048x2048 or 3072x3072x3 shadow cascades) are already ultra
            // high resolution; scaling them to 4608x4608 or 6144x6144 wastes
            // hundreds of MiB of VRAM and 2.25x-9x shadow fillrate. Returning
            // `Undesired` keeps standalone shadow passes at native 1x while
            // still scaling automatically if ever co-bound with a scaled color RT.
            // Below native resolution, scaling them saves both instead.
            return false;
        }
    }

    if info.height < 360 {
        let aspect_width = ((f64::from(info.height) / 9.0) * 16.0).ceil() as i32;
        let aspect_max_width = align_up_i32(aspect_width, width_alignment);
        let aspect_min_width = align_down_i32(aspect_width, width_alignment);

        if info.width >= aspect_min_width && info.width <= aspect_max_width {
            // Roughly-16:9 targets below 360p are typically blur/bloom buffers.
            return false;
        }
    }

    if info.width == info.height.wrapping_mul(info.height) {
        // Possibly a "3D texture" drawn onto a 2D surface (e.g. a tone-mapping
        // LUT generated without rendering into 3D slices).
        return false;
    }

    true
}

/// Compute the minimum texture width (in the same GOB) that would not lose data
/// for a render/copy region of `minimum_width`. Used when the exact texture
/// width is unknown. Mirrors C# `TextureCache.GetMinimumWidthInGob`.
#[must_use]
pub(crate) fn get_minimum_width_in_gob(
    width: i32,
    minimum_width: i32,
    bytes_per_pixel: i32,
    is_linear: bool,
) -> i32 {
    if is_linear || (minimum_width as u32) >= (width as u32) {
        return width;
    }

    let alignment = 64 / bytes_per_pixel;
    let width_aligned = align_up_i32(width, alignment);

    (width_aligned - alignment + 1).clamp(minimum_width, width_aligned)
}

#[cfg(test)]
mod tests {
    use super::{
        CachedTexture, DmaMatch, DmaSubrect, EvictionCause, PRESSURE_LIMITS, PressureLevel,
        SEVERE_PRESSURE_LIMITS, Superseded, TRIM_RETRY_FRAMES, TRIM_RETRY_FRAMES_SEVERE,
        TRIM_SETTLE_TIME, TRIM_SETTLE_TIME_SEVERE, TextureCache, get_minimum_width_in_gob,
        is_severe_pressure, is_upscale_compatible, is_upscale_compatible_for_scale,
        needs_auto_recompression, sampler_budget_limits, upscale_safe_mode,
        upscale_safe_mode_for_scale, vram_deficit_bytes,
    };
    use crate::gpu_context::tests::{MockRenderer, make_test_gpu_context};
    use crate::image::auto_delete_cache::{
        HEADROOM_MAX_FLUSH_COUNT_PER_TRIM, IdleLimits, SEVERE_MAX_FLUSH_COUNT_PER_TRIM,
        SEVERE_READ_BACK_IDLE_FRAMES, SPILL_READ_BACK_IDLE_FRAMES,
    };
    use crate::image::texture::Texture;
    use crate::image::{FormatInfo, TextureInfo, TextureScaleMode};
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use ryujinx_graphics_gal::{DepthStencilMode, Format, Renderer, SwizzleComponent, Target};
    use ryujinx_graphics_texture::size_info::SizeInfo;
    use ryujinx_memory::range::MultiRange;
    use std::sync::Arc;

    fn rgba8() -> FormatInfo {
        FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4)
    }

    fn bc1() -> FormatInfo {
        // 4x4 block-compressed -> is_compressed().
        FormatInfo::new(Format::Bc1RgbaUnorm, 4, 4, 8, 4)
    }

    fn info(
        width: i32,
        height: i32,
        levels: i32,
        target: Target,
        format_info: FormatInfo,
    ) -> TextureInfo {
        TextureInfo {
            gpu_address: 0x1000,
            width,
            height,
            depth_or_layers: 1,
            levels,
            samples_in_x: 1,
            samples_in_y: 1,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            ampere_gob: false,
            target,
            format_info,
            depth_stencil_mode: DepthStencilMode::Depth,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        }
    }

    #[test]
    fn safe_mode_accepts_widescreen_render_targets() {
        // 1280x720 RGBA8: not square, >= 360p, not a LUT -> safe to upscale.
        assert!(upscale_safe_mode(&info(
            1280,
            720,
            1,
            Target::Texture2D,
            rgba8()
        )));
    }

    #[test]
    fn safe_mode_rejects_game_textures_and_atlases() {
        // Square texture (likely a game texture / atlas / cubemap face).
        assert!(!upscale_safe_mode(&info(
            256,
            256,
            1,
            Target::Texture2D,
            rgba8()
        )));
        // Too many mip levels -> likely a game texture.
        assert!(!upscale_safe_mode(&info(
            1280,
            720,
            5,
            Target::Texture2D,
            rgba8()
        )));
        // Tiny dimensions.
        assert!(!upscale_safe_mode(&info(
            4,
            4,
            1,
            Target::Texture2D,
            rgba8()
        )));
        // Sub-360p 16:9 buffer (blur/bloom).
        assert!(!upscale_safe_mode(&info(
            256,
            144,
            1,
            Target::Texture2D,
            rgba8()
        )));
        // Large square depth/shadow maps (>= 2048x2048) stay Undesired to avoid
        // 4608x4608 / 6144x6144 overscaling, while smaller or non-square depth RTs scale.
        let d16 = FormatInfo::new(Format::D16Unorm, 1, 1, 2, 1);
        assert!(upscale_safe_mode(&info(
            1024,
            1024,
            1,
            Target::Texture2D,
            d16
        )));
        assert!(upscale_safe_mode(&info(
            2560,
            1440,
            1,
            Target::Texture2D,
            d16
        )));
        assert!(!upscale_safe_mode(&info(
            2048,
            2048,
            1,
            Target::Texture2D,
            d16
        )));
        assert!(!upscale_safe_mode(&info(
            3072,
            3072,
            1,
            Target::Texture2DArray,
            d16
        )));
    }

    #[test]
    fn large_square_depth_targets_only_scale_below_native_resolution() {
        let d16 = FormatInfo::new(Format::D16Unorm, 1, 1, 2, 1);
        let shadow_map = info(2048, 2048, 1, Target::Texture2D, d16);
        let cascades = info(3072, 3072, 1, Target::Texture2DArray, d16);
        for target in [shadow_map, cascades] {
            for (scale, mode) in [
                (0.5, TextureScaleMode::Eligible),
                (0.75, TextureScaleMode::Eligible),
                (1.0, TextureScaleMode::Undesired),
                (1.5, TextureScaleMode::Undesired),
                (2.0, TextureScaleMode::Undesired),
            ] {
                assert_eq!(is_upscale_compatible_for_scale(&target, false, scale), mode);
            }
            assert_eq!(
                is_upscale_compatible_for_scale(&target, true, 0.75),
                TextureScaleMode::Scaled
            );
        }

        // Square color textures of this size are not render targets at any scale.
        let atlas = info(2048, 2048, 1, Target::Texture2D, rgba8());
        assert_eq!(
            is_upscale_compatible_for_scale(&atlas, false, 0.75),
            TextureScaleMode::Undesired
        );
    }

    #[test]
    fn huge_render_targets_scale_below_native_resolution() {
        let single = info(6144, 6144, 1, Target::Texture2D, rgba8());
        let few_levels = info(8192, 8192, 3, Target::Texture2D, rgba8());
        // Takes 170 MiB at native resolution, and 96 MiB at 0.75x.
        let r16 = FormatInfo::new(Format::R16Unorm, 1, 1, 2, 1);
        let large_levels = info(8192, 8192, 5, Target::Texture2D, r16);
        for target in [single, few_levels, large_levels] {
            for scale in [0.5, 0.75] {
                assert_eq!(
                    is_upscale_compatible_for_scale(&target, true, scale),
                    TextureScaleMode::Scaled
                );
                // Not requested as a render target: may be a texture atlas.
                assert_eq!(
                    is_upscale_compatible_for_scale(&target, false, scale),
                    TextureScaleMode::Undesired
                );
            }
            for scale in [1.0, 1.5, 2.0] {
                assert_eq!(
                    is_upscale_compatible_for_scale(&target, true, scale),
                    TextureScaleMode::Undesired
                );
            }
        }

        // Smaller ones keep the usual rules, and compressed textures never scale.
        for (width, height, levels) in [(2048, 2048, 1), (4096, 2160, 5)] {
            let target = info(width, height, levels, Target::Texture2D, rgba8());
            assert_eq!(
                is_upscale_compatible_for_scale(&target, true, 0.75),
                TextureScaleMode::Undesired
            );
        }
        let compressed = info(8192, 8192, 1, Target::Texture2D, bc1());
        assert_eq!(
            is_upscale_compatible_for_scale(&compressed, true, 0.75),
            TextureScaleMode::Blacklisted
        );
    }

    #[test]
    fn huge_mip_pyramids_always_stay_native() {
        let r16 = FormatInfo::new(Format::R16Unorm, 1, 1, 2, 1);
        // The first one is a pyramid of Mario Kart World.
        for target in [
            info(8192, 8192, 14, Target::Texture2D, r16),
            info(8192, 8192, 14, Target::Texture2D, rgba8()),
            info(8192, 2048, 4, Target::Texture2D, rgba8()),
            // The last level would be 192x192 at 0.75x.
            info(8192, 8192, 6, Target::Texture2D, r16),
            // Some levels would have to be rounded.
            info(8200, 8200, 5, Target::Texture2D, r16),
        ] {
            for scale in [0.5, 0.75, 1.0, 2.0] {
                for with_upscale in [false, true] {
                    assert!(!upscale_safe_mode_for_scale(&target, with_upscale, scale));
                    assert_eq!(
                        is_upscale_compatible_for_scale(&target, with_upscale, scale),
                        TextureScaleMode::Undesired
                    );
                }
            }
        }
        let flat = info(6144, 6144, 1, Target::Texture2D, rgba8());
        assert!(upscale_safe_mode_for_scale(&flat, true, 0.75));
    }

    #[test]
    fn upscale_compatibility_classifies_targets() {
        // Compatible 2D target, safe: eligible without upscale, scaled with it.
        let good = info(1280, 720, 1, Target::Texture2D, rgba8());
        assert_eq!(
            is_upscale_compatible(&good, false),
            TextureScaleMode::Eligible
        );
        assert_eq!(is_upscale_compatible(&good, true), TextureScaleMode::Scaled);

        // Compatible target but unsafe -> undesired.
        let square = info(256, 256, 1, Target::Texture2D, rgba8());
        assert_eq!(
            is_upscale_compatible(&square, true),
            TextureScaleMode::Undesired
        );

        // Compressed -> blacklisted.
        let compressed = info(1280, 720, 1, Target::Texture2D, bc1());
        assert_eq!(
            is_upscale_compatible(&compressed, true),
            TextureScaleMode::Blacklisted
        );

        // Non-2D target -> blacklisted.
        let three_d = info(64, 64, 1, Target::Texture3D, rgba8());
        assert_eq!(
            is_upscale_compatible(&three_d, true),
            TextureScaleMode::Blacklisted
        );
    }

    #[test]
    fn minimum_width_in_gob_heuristic() {
        // Linear textures keep their width.
        assert_eq!(get_minimum_width_in_gob(100, 10, 4, true), 100);
        // A minimum at/above the width keeps the width.
        assert_eq!(get_minimum_width_in_gob(100, 200, 4, false), 100);
        // Otherwise, the smallest width that aligns to the same GOB: width 100,
        // bpp 4 -> alignment 16, aligned 112 -> clamp(97, 10, 112) = 97.
        assert_eq!(get_minimum_width_in_gob(100, 10, 4, false), 97);
    }

    /// The 2D-engine copy lookup builds a `TextureInfo` from a `TwodTexture`
    /// blit descriptor (mirrors the C# `FindOrCreateTexture(.., TwodTexture, ..)`
    /// overload) and maps the copy flags.
    #[test]
    fn find_or_create_texture_for_copy_builds_info_from_twod_descriptor() {
        use super::CopyTextureParams;
        use crate::engine::twod::TwodTexture;
        use crate::engine::types::{Boolean32, ColorFormat, GpuVa, MemoryLayout};

        // A 64x64 linear RGBA8 copy texture at GPU VA 0x1000, stride 256.
        let copy = TwodTexture {
            format: ColorFormat::R32G32B32A32Float,
            linear_layout: Boolean32::from(true),
            memory_layout: MemoryLayout::default(),
            depth: 1,
            layer: 0,
            stride: 256,
            width: 64,
            height: 64,
            address: GpuVa {
                high: 0,
                low: 0x1000,
            },
        };
        let params = CopyTextureParams {
            offset: 0,
            format_info: rgba8(),
            depth_alias: false,
            should_create: true,
            prefer_scaling: false,
            size_hint_width: 64,
            skip_sync: false,
            discard_data: false,
        };

        let mut cache = make_cache();
        cache.context().set_gpu_thread(); // caps for host-texture + group init
        let mm = crate::memory::MemoryManager::new(Box::new(Arc::new(make_test_physical_memory(
            0x10000,
        ))));
        mm.map(0x1000, 0x1000, 0x10000, crate::memory::PteKind::Pitch);
        let tex = cache
            .find_or_create_texture_for_copy(&mm, &copy, params)
            .expect("should create the copy texture");
        let got = tex.info();
        assert!(got.is_linear);
        assert_eq!(got.gpu_address, 0x1000);
        assert_eq!(got.height, 64);
        assert_eq!(got.stride, 256);
        assert_eq!(got.target, Target::Texture2D);
        // Linear width = stride / bpp = 256 / 4 = 64 (linear keeps its width).
        assert_eq!(got.width, 64);
        assert_eq!(got.format_info.bytes_per_pixel, 4);

        // With `should_create = false` on an empty cache, nothing is created
        // (the NO_CREATE flag mapping).
        let mut empty = make_cache();
        assert!(
            empty
                .find_or_create_texture_for_copy(
                    &mm,
                    &copy,
                    CopyTextureParams {
                        should_create: false,
                        ..params
                    },
                )
                .is_none(),
        );
    }

    fn make_cache() -> TextureCache<MockRenderer> {
        TextureCache::new(
            Arc::new(make_test_gpu_context()),
            Arc::new(make_test_physical_memory(0x10000)),
        )
    }

    fn make_texture(address: u64, size: u64) -> Arc<Texture<MockRenderer>> {
        Texture::new(
            Arc::new(make_test_gpu_context()),
            Arc::new(make_test_physical_memory(0x10000)),
            info(64, 64, 1, Target::Texture2D, rgba8()),
            SizeInfo::new_linear(size as i32),
            MultiRange::single(address, size),
            TextureScaleMode::Undesired,
        )
    }

    #[test]
    fn index_overlap_query_and_removal() {
        let mut cache = make_cache();
        let a = make_texture(0x1000, 0x1000); // [0x1000, 0x2000)
        let b = make_texture(0x5000, 0x1000); // [0x5000, 0x6000)

        cache.add_to_index(&a);
        cache.add_to_index(&b);
        assert_eq!(cache.indexed_count(), 2);

        // A query overlapping only `a`'s range returns just `a`.
        let hits = cache.find_overlaps(&MultiRange::single(0x1800, 0x100));
        assert_eq!(hits.len(), 1);
        assert!(Arc::ptr_eq(&hits[0], &a));

        // A query covering both ranges returns both.
        assert_eq!(
            cache.find_overlaps(&MultiRange::single(0x0, 0x10000)).len(),
            2
        );

        // Removing `a` from the index drops it from overlap queries.
        assert!(cache.remove_texture_from_cache(&a));
        assert_eq!(cache.indexed_count(), 1);
        assert!(
            cache
                .find_overlaps(&MultiRange::single(0x1800, 0x100))
                .is_empty()
        );
        // Removing again is a no-op.
        assert!(!cache.remove_texture_from_cache(&a));
    }

    #[test]
    fn find_matching_texture_returns_exact_match() {
        use crate::image::TextureSearchFlags;

        let mut cache = make_cache();
        let tex = make_texture(0x1000, 0x1000);
        cache.add_to_index(&tex);

        let info = tex.info();
        let range = tex.range();

        // An identical info at the same range/address resolves to the texture.
        let found =
            cache.find_matching_texture(0x1000, &info, TextureSearchFlags::NONE, Some(&range));
        assert!(found.is_some_and(|t| Arc::ptr_eq(&t, &tex)));

        // A differently-sized info is not an exact match.
        let mut wider = info;
        wider.width = 128;
        assert!(
            cache
                .find_matching_texture(0x1000, &wider, TextureSearchFlags::NONE, Some(&range))
                .is_none()
        );

        // No texture indexed at an unrelated address.
        assert!(
            cache
                .find_matching_texture(0x9000, &info, TextureSearchFlags::NONE, Some(&range))
                .is_none()
        );
    }

    #[test]
    fn find_or_create_creates_then_finds() {
        use crate::image::TextureSearchFlags;

        let mut cache = make_cache();
        cache.context().set_gpu_thread(); // caps for host-texture + group init
        let tex_info = info(64, 64, 1, Target::Texture2D, rgba8());
        let range = MultiRange::single(0x1000, 64 * 64 * 4);

        // A miss creates a fully-initialized texture (host backing + group) and
        // registers it.
        let created = cache
            .find_or_create_texture(
                0x1000,
                tex_info,
                TextureSearchFlags::NONE,
                Some(range.clone()),
                0,
            )
            .expect("created");
        assert!(created.has_group(), "group initialized");
        assert!(created.host_texture().is_some(), "host backing allocated");
        assert_eq!(cache.indexed_count(), 1);

        // The same info/range resolves to the same texture (no duplicate).
        let again = cache
            .find_or_create_texture(0x1000, tex_info, TextureSearchFlags::NONE, Some(range), 0)
            .expect("found");
        assert!(Arc::ptr_eq(&created, &again));
        assert_eq!(cache.indexed_count(), 1, "no duplicate created");

        // NO_CREATE on a miss yields nothing and creates nothing.
        let miss = cache.find_or_create_texture(
            0x9000,
            tex_info,
            TextureSearchFlags::NO_CREATE,
            Some(MultiRange::single(0x9000, 0x1000)),
            0,
        );
        assert!(miss.is_none());
        assert_eq!(cache.indexed_count(), 1);
    }

    #[test]
    fn texture_cache_creates_textures_on_the_real_vulkan_backend() {
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::TextureSearchFlags;
        use ryujinx_common::configuration::DirtyHacks;
        use ryujinx_graphics_vulkan::VulkanRenderer;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        // Drive the gpu-crate texture cache with a real Vulkan backend: a miss
        // creates a texture whose host backing is a live `VulkanTexture` (via
        // `VulkanRenderer::create_texture`) with a real tracking group.
        let ctx = Arc::new(GpuContext::new(
            renderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut cache = TextureCache::new(ctx, pm);

        let info = info(64, 64, 1, Target::Texture2D, rgba8());
        let range = MultiRange::single(0x1000, 64 * 64 * 4);
        let texture = cache
            .find_or_create_texture(0x1000, info, TextureSearchFlags::NONE, Some(range), 0)
            .expect("texture created on the Vulkan backend");

        assert_eq!(texture.width(), 64);
        assert_eq!(texture.height(), 64);
        assert!(
            texture.has_group(),
            "tracking group initialized on the real backend"
        );
        assert!(
            texture.host_texture_present(),
            "real Vulkan host texture allocated"
        );
        assert_eq!(cache.indexed_count(), 1);
    }

    #[test]
    fn lift_registers_texture_in_deletion_cache() {
        let mut cache = make_cache();
        let tex = make_texture(0x1000, 0x1000);
        assert!(tex.cache_node().is_none());

        cache.lift(&tex);
        assert!(
            tex.cache_node().is_some(),
            "lifted into the AutoDeleteCache"
        );
    }

    #[test]
    fn layout_incompatible_gob_aligned_rt_copies_to_cropped_present_texture_on_vulkan() {
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::TextureSearchFlags;
        use ryujinx_common::configuration::DirtyHacks;
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_vulkan::VulkanRenderer;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let ctx = Arc::new(GpuContext::new(
            renderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        // 64x128 RGBA8 with gob_y=16 (aligned height 128) = 32768 bytes.
        let pm = Arc::new(make_test_physical_memory(0x20000));
        let mut cache = TextureCache::new(ctx, pm);

        let mut rt_info = info(64, 128, 1, Target::Texture2D, rgba8());
        rt_info.gob_blocks_in_y = 16;
        let rt_size = rt_info.calculate_size_info(0);
        let range = MultiRange::single(0x1000, rt_size.total_size as u64);

        // 1. Create GOB-aligned render target (64x128), fill with red on GPU, mark modified.
        let rt = cache
            .find_or_create_texture(
                0x1000,
                rt_info,
                TextureSearchFlags::WITH_UPSCALE,
                Some(range.clone()),
                0,
            )
            .expect("rt created");
        let red_rt: Vec<u8> = [255u8, 0, 0, 255].repeat(64 * 128);
        rt.with_host_texture(|h| h.expect("host").set_data(red_rt));
        rt.signal_modifying(true);
        rt.signal_modifying(false);

        // 2. Present looks up cropped 64x96 texture with same aligned GOB size.
        let mut present_info = rt_info;
        present_info.height = 96;
        let present = cache
            .find_or_create_texture(
                0x1000,
                present_info,
                TextureSearchFlags::WITH_UPSCALE,
                Some(range.clone()),
                0,
            )
            .expect("present created");
        assert!(!Arc::ptr_eq(&rt, &present));
        let px1 = present.with_host_texture(|h| h.expect("host").get_data());
        assert_eq!(&px1[0..4], &[255, 0, 0, 255], "initial GPU copy from RT");

        // 3. Subsequent frame: GPU draws green into RT, Present syncs via deferred copy.
        let green_rt: Vec<u8> = [0u8, 255, 0, 255].repeat(64 * 128);
        rt.with_host_texture(|h| h.expect("host").set_data(green_rt));
        rt.signal_modifying(true);
        rt.signal_modifying(false);

        let present2 = cache
            .find_or_create_texture(
                0x1000,
                present_info,
                TextureSearchFlags::WITH_UPSCALE,
                Some(range),
                0,
            )
            .expect("present exact match");
        assert!(Arc::ptr_eq(&present, &present2));
        let px2 = present2.with_host_texture(|h| h.expect("host").get_data());
        assert_eq!(
            &px2[0..4],
            &[0, 255, 0, 255],
            "deferred GPU copy on frame 2"
        );
    }

    #[test]
    fn disposal_sets_disposed_flag_and_synchronizes_dependents() {
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::image::TextureSearchFlags;
        use ryujinx_common::configuration::DirtyHacks;
        use ryujinx_graphics_gal::Texture as _;
        use ryujinx_graphics_vulkan::VulkanRenderer;

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let ctx = Arc::new(GpuContext::new(
            renderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20000));
        let mut cache = TextureCache::new(ctx, pm);

        let mut rt_info = info(64, 128, 1, Target::Texture2D, rgba8());
        rt_info.gob_blocks_in_y = 16;
        let rt_size = rt_info.calculate_size_info(0);
        let range = MultiRange::single(0x1000, rt_size.total_size as u64);

        let rt = cache
            .find_or_create_texture(
                0x1000,
                rt_info,
                TextureSearchFlags::WITH_UPSCALE,
                Some(range.clone()),
                0,
            )
            .expect("rt created");
        let mut present_info = rt_info;
        present_info.height = 96;
        let present = cache
            .find_or_create_texture(
                0x1000,
                present_info,
                TextureSearchFlags::WITH_UPSCALE,
                Some(range),
                0,
            )
            .expect("present created");

        // Write blue to RT, mark modified, then dispose RT before `present`
        // syncs: `decrement_reference_count` must call `synchronize_dependents`
        // so `present` receives the blue pixels before `rt`'s host image drops.
        let blue_rt: Vec<u8> = [0u8, 0, 255, 255].repeat(64 * 128);
        rt.with_host_texture(|h| h.expect("host").set_data(blue_rt));
        rt.signal_modifying(true);
        rt.signal_modifying(false);

        assert!(!rt.is_disposed());
        // `find_or_create_texture` lifted `rt` into the AutoDeleteCache with refcount = 1.
        assert!(
            rt.decrement_reference_count(),
            "decrementing the cache refcount to 0 disposes the texture"
        );
        assert!(rt.is_disposed(), "refcount 0 marks texture disposed");

        let px = present.with_host_texture(|h| h.expect("host").get_data());
        assert_eq!(
            &px[0..4],
            &[0, 0, 255, 255],
            "dependent texture synced before source disposal"
        );
    }

    #[test]
    fn with_target_host_texture_lazy_array_view_does_not_deadlock_on_info_read() {
        use crate::image::TextureSearchFlags;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut cache = TextureCache::new(ctx, pm);
        let tex_info = info(32, 32, 1, Target::Texture2D, rgba8());
        let tex = cache
            .find_or_create_texture(
                0x1000,
                tex_info,
                TextureSearchFlags::NONE,
                Some(MultiRange::single(0x1000, 0x1000)),
                0,
            )
            .expect("2d texture created");

        // Requesting a Texture2DArray view over a Texture2D takes the write-lock
        // lazy-view creation path; downgrading before invoking the closure ensures
        // reading `tex.info()` inside the closure never self-deadlocks.
        let saw_target = tex.with_target_host_texture(Target::Texture2DArray, |host| {
            assert!(host.is_some(), "lazy 2DArray view must be created");
            tex.info().target
        });
        assert_eq!(saw_target, Target::Texture2D);
    }

    #[test]
    fn invalidate_overlapping_range_clears_gpu_modified_for_subsequent_sync() {
        use crate::image::TextureSearchFlags;
        use ryujinx_graphics_gal::Texture as _;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut cache = TextureCache::new(ctx, Arc::clone(&pm));

        let mut tex_info = info(4, 4, 1, Target::Texture2D, rgba8());
        tex_info.is_linear = true;
        tex_info.stride = 16;
        let range = MultiRange::single(0x1000, 64);

        // Initial guest pixels: red.
        let red: Vec<u8> = [255u8, 0, 0, 255].repeat(16);
        pm.write(0x1000, &red);
        let tex = cache
            .find_or_create_texture(0x1000, tex_info, TextureSearchFlags::NONE, Some(range), 0)
            .expect("linear texture created");
        tex.synchronize_memory();

        // Simulate a complete DMA fast-path upload directly to the host texture
        // (green), marking the texture GPU-modified.
        let green: Vec<u8> = [0u8, 255, 0, 255].repeat(16);
        tex.with_host_texture(|h| h.expect("host").set_data(green));
        tex.signal_modified();

        // Flush GPU-modified contents back to guest memory (simulating pre-DMA
        // flush), patch guest memory with blue, and invalidate the cache range.
        cache.flush_overlapping_range(0x1000, 64);
        assert_eq!(
            &pm.get_span(0x1000, 4, false),
            &[0, 255, 0, 255],
            "flush_overlapping_range must write GPU-modified pixels back to guest memory"
        );
        let blue: Vec<u8> = [0u8, 0, 255, 255].repeat(16);
        pm.write(0x1000, &blue);
        cache.invalidate_overlapping_range(0x1000, 64);
        assert!(!tex.is_gpu_modified());

        // Next synchronize_memory must upload the fresh guest pixels (blue)
        // rather than discarding the dirty flag due to stale `modified` state.
        tex.synchronize_memory();
        let host_px = tex.with_host_texture(|h| h.expect("host").get_data());
        assert_eq!(
            &host_px[0..4],
            &[0, 0, 255, 255],
            "invalidate_overlapping_range must allow synchronize_memory to re-upload guest writes"
        );
    }

    /// Inline uploads of a few bytes, for example of constants next to a texture that is
    /// not even in use anymore, must not make all of it being compared every time.
    #[test]
    fn small_dma_writes_only_load_the_parts_they_touch() {
        use crate::image::TextureSearchFlags;
        use ryujinx_graphics_gal::Texture as _;

        const ADDRESS: u64 = 0x1_0000;
        const SIZE: usize = 1024 * 1024;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20_0000));
        let mut cache = TextureCache::new(ctx, Arc::clone(&pm));
        let mut tex_info = info(512, 512, 1, Target::Texture2DArray, rgba8());
        tex_info.gob_blocks_in_y = 16;
        let range = MultiRange::single(ADDRESS, SIZE as u64);
        let tex = cache
            .find_or_create_texture(ADDRESS, tex_info, TextureSearchFlags::NONE, Some(range), 0)
            .expect("texture created");
        let host_data = || tex.with_host_texture(|h| h.expect("host").get_data());
        let dma_write = |offset: u64, value: u8| {
            pm.write_untracked(ADDRESS + offset, &[value; 130]);
            cache.invalidate_overlapping_range(ADDRESS + offset, 130);
            tex.synchronize_memory();
        };
        // Enough small updates to start keeping track of its parts.
        for value in 1..12 {
            dma_write(40, value);
        }
        let uploaded = host_data();
        let is_current = || tex.compared_data().expect("kept") == pm.get_span(ADDRESS, SIZE, false);
        assert!(is_current());

        // Nobody announced this write, so it is only found by comparing everything.
        pm.write_untracked(ADDRESS + 0x8_0000, &[0xEE; 4]);
        dma_write(40, 0x20);
        assert!(!is_current(), "only the first part was compared");
        dma_write(0x8_0100, 0x21);
        assert!(is_current());
        assert!(host_data() == uploaded, "nothing was uploaded as a whole");

        // What the GPU rendered in the meantime is discarded everywhere.
        tex.with_host_texture(|h| h.expect("host").set_data(vec![0xCC; SIZE]));
        tex.signal_modified();
        dma_write(40, 0x22);
        assert!(host_data() != vec![0xCC; SIZE]);
        assert!(!tex.is_gpu_modified());
    }

    #[test]
    fn bindless_store_marks_a_texture_again_after_a_dma_write() {
        use crate::image::TextureSearchFlags;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut cache = TextureCache::new(ctx, pm);

        let range = MultiRange::single(0x1000, 0x400);
        let tex_info = info(16, 16, 1, Target::Texture2D, rgba8());
        let tex = cache
            .find_or_create_texture(0x1000, tex_info, TextureSearchFlags::NONE, Some(range), 0)
            .expect("texture created");
        tex.synchronize_memory();
        tex.signal_modified_bindless();
        assert!(tex.is_gpu_modified());
        assert!(tex.is_store_signal_noop());

        cache.invalidate_overlapping_range(0x1000, 0x10);
        tex.synchronize_memory();
        assert!(!tex.is_gpu_modified());
        assert!(!tex.is_store_signal_noop());
        tex.signal_modified_bindless();
        assert!(tex.is_gpu_modified(), "or the store is never read back");
    }

    #[test]
    fn flush_overlapping_range_does_not_clobber_post_gpu_cpu_writes() {
        use crate::image::TextureSearchFlags;
        use ryujinx_graphics_gal::Texture as _;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10000));
        let mut cache = TextureCache::new(ctx, Arc::clone(&pm));

        let mut tex_info = info(4, 4, 1, Target::Texture2D, rgba8());
        tex_info.is_linear = true;
        tex_info.stride = 16;
        let range = MultiRange::single(0x1000, 64);

        let tex = cache
            .find_or_create_texture(
                0x1000,
                tex_info,
                TextureSearchFlags::DISCARD_DATA,
                Some(range),
                0,
            )
            .expect("linear texture created");

        // GPU clears texture to black and signals modification.
        tex.with_host_texture(|h| h.expect("host").set_data(vec![0u8; 64]));
        tex.signal_modified();

        // Guest CPU subsequently writes fresh non-zero bytes into the same pool.
        let fresh: Vec<u8> = [0x11u8, 0x22, 0x33, 0x44].repeat(16);
        pm.write(0x1000, &fresh);

        // A later flush_overlapping_range must NOT overwrite the newer CPU
        // bytes with stale GPU zeros, and must clear the GPU-modified flag.
        cache.flush_overlapping_range(0x1000, 16);
        assert_eq!(
            &pm.get_span(0x1000, 4, false),
            &[0x11, 0x22, 0x33, 0x44],
            "flush_overlapping_range must not overwrite newer CPU writes with stale GPU data"
        );
        assert!(!tex.is_gpu_modified());
    }

    #[test]
    fn memory_unmapped_handler_evicts_pool_slot_and_clears_gpu_modified() {
        use crate::image::TextureDescriptor;
        use crate::image::texture_pool::TexturePool;
        use crate::memory::{MemoryManager, PteKind};
        use ryujinx_memory::range::AddressRange;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        // Map GPU VA 0x10_0000 -> PA 0x2000 (initial texture backing).
        mm.map(0x2000, 0x10_0000, 0x2000, PteKind::Pitch);

        // Write a valid block-linear 4x4 R8G8B8A8_UNORM descriptor into pool slot 0 at PA 0x0000.
        let desc = TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: 0x10_0000,
            word2: 0,
            word3: 0,
            word4: 3 | (1 << 23),
            word5: 3,
            word6: 0,
            word7: 0,
        };
        let desc_bytes: [u8; 32] = [
            desc.word0.to_le_bytes(),
            desc.word1.to_le_bytes(),
            desc.word2.to_le_bytes(),
            desc.word3.to_le_bytes(),
            desc.word4.to_le_bytes(),
            desc.word5.to_le_bytes(),
            desc.word6.to_le_bytes(),
            desc.word7.to_le_bytes(),
        ]
        .concat()
        .try_into()
        .expect("32-byte descriptor");
        pm.write(0x0000, &desc_bytes);

        let mut pool = TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0x0000, 8);
        let first = pool.get(0, &mm, &mut cache).expect("slot 0 resolved");
        first.signal_modified();
        assert!(
            first
                .with_group(super::super::texture_group::TextureGroup::any_modified)
                .unwrap_or(false),
            "texture group should be marked GPU-modified"
        );
        let seq_before = pool.check_modified(&mut cache);

        // Simulate unmapping/remapping GPU VA 0x10_0000 to a fresh physical page PA 0x6000.
        let unmap_range = MultiRange::single(0x2000, 0x2000);
        let affected = cache.memory_unmapped_handler(&unmap_range);
        assert_eq!(affected.len(), 1);
        assert!(
            !first
                .with_group(super::super::texture_group::TextureGroup::any_modified)
                .unwrap_or(true),
            "unmapping must clear GPU-modified flags on the unmapped range"
        );
        mm.map(0x6000, 0x10_0000, 0x2000, PteKind::Pitch);
        for tex in affected {
            tex.update_pool_mappings();
        }

        // Next lookup in slot 0 must drain the invalidation queue, bump pool
        // modified_sequence, and resolve a fresh texture backed by PA 0x6000.
        let second = pool
            .get(0, &mm, &mut cache)
            .expect("slot 0 re-resolved after remap");
        assert!(
            !Arc::ptr_eq(&first, &second),
            "remapped GPU VA must evict the stale cached texture from TexturePool"
        );
        assert!(
            pool.check_modified(&mut cache) > seq_before,
            "pool modified_sequence must advance when unmap invalidates a slot"
        );
        assert_eq!(second.range().get_sub_range(0).address(), 0x6000);
        // Ensure the replaced old texture had its host image released cleanly.
        assert!(first.is_disposed());
        // Verify fresh texture has a live host image.
        assert!(
            second
                .with_host_texture(|h| h.map(ryujinx_graphics_gal::Texture::width))
                .is_some()
        );
    }

    #[test]
    fn sampler_budget_scales_with_physical_vram() {
        use crate::graphics_config::VramUsageMode;
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        let b_4g =
            TextureCache::<MockRenderer>::sampler_budget_for_mode(VramUsageMode::Balanced, 4 * GIB);
        let c_4g = TextureCache::<MockRenderer>::sampler_budget_for_mode(
            VramUsageMode::Conservative,
            4 * GIB,
        );
        let b_16g = TextureCache::<MockRenderer>::sampler_budget_for_mode(
            VramUsageMode::Balanced,
            16 * GIB,
        );

        assert!(
            b_4g <= 2048 * MIB,
            "4 GiB GPU balanced sampler budget must stay well under 4 GiB VRAM (got {} MiB)",
            b_4g / MIB
        );
        assert_eq!(b_4g, 1536 * MIB);
        assert_eq!(c_4g, 1536 * MIB);
        assert_eq!(
            b_16g,
            3584 * MIB,
            "16 GiB GPU preserves original 3584 MiB balanced ceiling"
        );

        // What the driver leaves of a GTX 1650.
        let b_live = TextureCache::<MockRenderer>::sampler_budget_for_mode(
            VramUsageMode::Balanced,
            3300 * MIB,
        );
        assert_eq!(b_live, 1452 * MIB);
    }

    #[test]
    fn effective_gpu_memory_follows_the_live_budget_of_small_cards() {
        use crate::graphics_config::VramUsageMode::{Aggressive, Balanced, Conservative, HighEnd};

        const MIB: u64 = 1024 * 1024;
        let effective_mib = |mode, maximum_mib: u64, live_mib| {
            TextureCache::<MockRenderer>::effective_gpu_memory(mode, maximum_mib * MIB, live_mib)
                / MIB
        };
        for mode in [Conservative, Balanced] {
            assert_eq!(effective_mib(mode, 4096, 3300), 3300);
            assert_eq!(effective_mib(mode, 4096, 0), 4096, "budget unknown");
            assert_eq!(effective_mib(mode, 4096, 1), 2048, "low for a moment");
            assert_eq!(effective_mib(mode, 4096, 5000), 4096);
            assert_eq!(effective_mib(mode, 0, 3300), 0, "size unknown");
            // A low budget must not turn a larger card into a small one.
            assert_eq!(effective_mib(mode, 4608, 4000), 4000);
            assert_eq!(effective_mib(mode, 4609, 4000), 4609);
            assert_eq!(effective_mib(mode, 8192, 4000), 8192);
        }
        for mode in [Aggressive, HighEnd] {
            assert_eq!(effective_mib(mode, 4096, 3300), 4096);
        }
    }

    #[test]
    fn initialize_sizes_both_caches_for_the_live_budget() {
        const MIB: u64 = 1024 * 1024;
        // The mock reports a 4 GiB card, and the mode is `Balanced`.
        for (live_mib, cache_mib, sampler_mib) in
            [(3300, 512, 1452), (0, 512, 1536), (100, 384, 901)]
        {
            let mut h = PressureHarness::new(0, live_mib, 0);
            h.cache.initialize(16 * 1024 * MIB);
            assert_eq!(h.cache.cache.max_cache_memory_usage() / MIB, cache_mib);
            assert_eq!(h.cache.sampler_budget_bytes / MIB, sampler_mib);
        }
    }

    #[test]
    fn dispose_breaks_parent_view_arc_cycles_and_releases_gpu_context() {
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x100_000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let tex_info = info(64, 64, 1, Target::Texture2D, rgba8());
        let size_info = ryujinx_graphics_texture::size_info::SizeInfo::new_linear(64 * 64 * 4);
        let range = MultiRange::single(0x1000, (64 * 64 * 4) as u64);

        let parent = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            tex_info,
            size_info.clone(),
            range.clone(),
            TextureScaleMode::Undesired,
        );
        parent.create_default_host_texture();
        parent.initialize_group(false, false);
        let view = parent
            .create_view(tex_info, size_info, range, 0, 0)
            .expect("create view");
        cache.add_to_index(&parent);
        cache.lift(&parent);
        cache.add_to_index(&view);
        cache.lift(&view);
        let weak_parent = Arc::downgrade(&parent);
        let weak_view = Arc::downgrade(&view);
        drop(parent);
        drop(view);

        // Before dispose, parent <-> view strong Arc cycle keeps both alive.
        assert!(weak_parent.upgrade().is_some());
        assert!(weak_view.upgrade().is_some());

        cache.dispose();
        drop(cache);

        assert!(
            weak_parent.upgrade().is_none(),
            "TextureCache::dispose must break parent/view Arc cycle"
        );
        assert!(
            weak_view.upgrade().is_none(),
            "TextureCache::dispose must drop view Arc cleanly"
        );
        assert_eq!(
            Arc::strong_count(&ctx),
            1,
            "GpuContext strong count must return to 1 after TextureCache::dispose"
        );
    }

    #[test]
    fn vram_deficit_starts_below_the_headroom_and_covers_only_what_is_missing() {
        const MIB: u64 = 1024 * 1024;
        // A 4 GiB card: 257 MiB (8%) of headroom, plus 32 MiB (1%) when trimming.
        assert_eq!(vram_deficit_bytes(0, 3214), 0);
        assert_eq!(vram_deficit_bytes(2957, 3214), 0);
        assert_eq!(vram_deficit_bytes(2958, 3214), 33 * MIB);
        assert_eq!(vram_deficit_bytes(3212, 3214), 287 * MIB);
        assert_eq!(vram_deficit_bytes(3300, 3214), 375 * MIB, "over budget");
        // Tiny budgets keep at least 224 MiB free, plus 10 MiB (1%).
        assert_eq!(vram_deficit_bytes(776, 1000), 0);
        assert_eq!(vram_deficit_bytes(777, 1000), 11 * MIB);
        // At most 288 MiB and 32 MiB up to 4608 MiB, 1013 MiB (22%) and 256 MiB above.
        assert_eq!(vram_deficit_bytes(4320, 4608), 0);
        assert_eq!(vram_deficit_bytes(4321, 4608), 33 * MIB);
        assert_eq!(vram_deficit_bytes(3596, 4609), 0);
        assert_eq!(vram_deficit_bytes(3597, 4609), 257 * MIB);
        // Large cards do not have to keep several GiB unused.
        assert_eq!(vram_deficit_bytes(23_000, 24_100), 0);
        assert!(vram_deficit_bytes(23_500, 24_100) > 0);
        assert_eq!(vram_deficit_bytes(3000, 0), 0, "usage unknown");
    }

    #[test]
    fn unified_memory_is_trimmed_once_ram_runs_low() {
        // An iGPU of a 16 GiB laptop can use most of the RAM as far as its driver is
        // concerned, so its heap alone would not cause evictions before 13.5 GiB.
        const HEAP_MIB: u64 = 14_848;
        assert_eq!(vram_deficit_bytes(3000, HEAP_MIB), 0);

        // The backend reports what is in use plus the RAM that can still be spared.
        let budget_mib = |spare_mib: u64| HEAP_MIB.min(3000 + spare_mib);
        assert_eq!(vram_deficit_bytes(3000, budget_mib(12_000)), 0);
        assert_eq!(vram_deficit_bytes(3000, budget_mib(2000)), 0);
        assert_eq!(vram_deficit_bytes(3000, budget_mib(300)), 0);
        for spare_mib in [250, 100, 0] {
            let budget_mib = budget_mib(spare_mib);
            assert!(vram_deficit_bytes(3000, budget_mib) > 0, "{spare_mib}");
        }
        assert!(!is_severe_pressure(3000, budget_mib(250)));
        assert!(is_severe_pressure(3000, budget_mib(100)));
    }

    #[test]
    fn severe_pressure_on_small_cards_starts_before_the_render_target_reserve() {
        // Small cards (<= 4608 MiB): 96% of the budget, or less than 128 MiB free.
        assert!(!is_severe_pressure(3932, 4096));
        assert!(is_severe_pressure(3933, 4096), "96%");
        assert!(!is_severe_pressure(3085, 3214));
        assert!(is_severe_pressure(3086, 3214));
        assert!(!is_severe_pressure(872, 1000));
        assert!(is_severe_pressure(873, 1000), "127 MiB free");
        assert!(is_severe_pressure(3300, 3214), "over budget");
        assert!(!is_severe_pressure(4423, 4608));
        assert!(is_severe_pressure(4424, 4608));
        // A GTX 1650 has 131 MiB free at 96%.
        assert!(!is_severe_pressure(3162, 3294));
        assert!(is_severe_pressure(3163, 3294));
        // Textures are evicted at that level once less than 128 MiB remain free.
        for budget_mib in [1000, 2048, 3214, 3294, 4096, 4608] {
            let used_mib = budget_mib - 127;
            assert!(is_severe_pressure(used_mib, budget_mib), "{budget_mib}");
            assert!(vram_deficit_bytes(used_mib, budget_mib) > 0, "{budget_mib}");
        }
        assert!(!is_severe_pressure(0, 0), "usage unknown");
        // Larger cards (> 4608 MiB) retain the 92% / 192 MiB severe threshold.
        assert!(!is_severe_pressure(4239, 4609));
        assert!(is_severe_pressure(4240, 4609));
    }

    /// Only a growing spill evicts ASTC textures after a few seconds, and it does so even
    /// right after a scan with longer idle times came up empty.
    #[test]
    fn astc_idle_time_shrinks_with_the_pressure_level() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;

        let astc_limits = [
            PressureLevel::Reclaim,
            PressureLevel::Normal,
            PressureLevel::Severe,
            PressureLevel::Spilling,
        ]
        .map(|level| level.limits().last().expect("limits").astc);
        assert_eq!(astc_limits, [3600, 720, 600, 480]);

        // 95% used without spilling.
        let mut h = PressureHarness::new(3891, 4096, 0);
        let astc = h.insert_cold_astc(0x1000);
        for _ in 0..500 {
            h.ctx.advance_frame();
        }
        let now = Instant::now();
        h.cache.evict_for_vram_pressure_at(now);
        assert!(!astc.is_disposed(), "idle for 500 of 600 frames");
        h.spill_bytes.store(1024 * 1024, Relaxed);
        h.cache.evict_for_vram_pressure_at(now);
        assert!(astc.is_disposed(), "idle for more than 480 frames");
    }

    #[test]
    fn small_cards_recompress_astc_from_the_start() {
        assert!(needs_auto_recompression(0, 3214, 0), "nothing used");
        assert!(needs_auto_recompression(1000, 3214, 1), "spilled before");
        assert!(needs_auto_recompression(0, 4608, 0));
        // Slightly larger budgets wait for 70%.
        assert!(!needs_auto_recompression(3226, 4609, 0));
        assert!(needs_auto_recompression(3227, 4609, 0), "70% used");
        assert!(!needs_auto_recompression(3583, 5120, 0));
        assert!(needs_auto_recompression(3584, 5120, 0), "70% used");
        // Large cards stay off during normal usage, but activate under >= 80% usage or >= 64 MiB spill.
        assert!(
            !needs_auto_recompression(6000, 8000, 1),
            "large card normal"
        );
        assert!(
            needs_auto_recompression(6400, 8000, 0),
            "large card 80% used"
        );
        assert!(
            needs_auto_recompression(4000, 11264, 64 * 1024 * 1024),
            "large card significant spill"
        );
        assert!(!needs_auto_recompression(0, 0, 0), "usage unknown");

        // Tight physical host RAM (<= 18 GiB) triggers ASTC savings for Switch 2
        // (Ampere) titles once RSS reaches 58% (avoiding CPU BC7 overhead on titles
        // with small working sets), and >= 72% RSS triggers on any host.
        let gib = 1024 * 1024 * 1024;
        assert!(!super::host_ram_triggers_astc_savings(0, 8192, true));
        assert!(!super::host_ram_triggers_astc_savings(12 * gib, 5000, true));
        assert!(super::host_ram_triggers_astc_savings(12 * gib, 7200, true));
        assert!(!super::host_ram_triggers_astc_savings(
            12 * gib,
            7200,
            false
        ));
        assert!(super::host_ram_triggers_astc_savings(12 * gib, 9000, false));
        assert!(!super::host_ram_triggers_astc_savings(16 * gib, 8000, true));
        assert!(
            super::host_ram_triggers_astc_savings(16 * gib, 9600, true),
            "16 GiB <= 18 GiB triggers Ampere ASTC savings at >= 58% RSS"
        );
        assert!(
            !super::host_ram_triggers_astc_savings(16 * gib, 9600, false),
            "non-Ampere titles on 16 GiB keep the 72% RSS threshold"
        );
        assert!(super::host_ram_triggers_astc_savings(16 * gib, 11800, true));
        assert!(!super::host_ram_triggers_astc_savings(
            32 * gib,
            16000,
            true
        ));
    }

    #[test]
    fn astc_textures_follow_the_recompression_of_their_overlaps() {
        let mut cache = make_cache();
        let ctx = Arc::clone(cache.context());
        let astc = || {
            Texture::new(
                Arc::clone(&ctx),
                Arc::new(make_test_physical_memory(0x10000)),
                info(
                    64,
                    64,
                    1,
                    Target::Texture2D,
                    FormatInfo::new(Format::Astc4x4Unorm, 4, 4, 16, 4),
                ),
                SizeInfo::new_linear(64 * 64),
                MultiRange::single(0x1000, 64 * 64),
                TextureScaleMode::Blacklisted,
            )
        };
        let old = astc();
        old.set_recompress_astc(false);

        // Pressure turned recompression on after `old` was created.
        cache.auto_recompress = true;
        let unrelated = astc();
        unrelated.set_recompress_astc(false);
        cache.choose_recompression(&unrelated, &[make_texture(0x1000, 0x1000)]);
        assert!(unrelated.recompresses_astc());

        let overlapping = astc();
        overlapping.set_recompress_astc(false);
        cache.choose_recompression(&overlapping, &[Arc::clone(&old)]);
        assert!(!overlapping.recompresses_astc());
    }

    /// A render target whose descriptor stays in a texture pool is written back and
    /// freed once cold, and loaded again with the same content when it is sampled.
    #[test]
    fn cold_render_target_in_a_pool_is_freed_without_losing_content() {
        use crate::image::texture_pool::{TexturePool, get_info};
        use crate::image::{TextureDescriptor, TextureSearchFlags};
        use crate::memory::{MemoryManager, PteKind};
        use ryujinx_graphics_gal::Texture as _;

        const SIZE: u64 = 512 * 512 * 4;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x20_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        mm.map(0x10000, 0x10_0000, SIZE, PteKind::Pitch);

        // A block-linear 512x512 RGBA8 texture in slot 0.
        let desc = TextureDescriptor {
            word0: 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16),
            word1: 0x10_0000,
            word2: 0,
            word3: 0,
            word4: 511 | (1 << 23),
            word5: 511,
            word6: 0,
            word7: 0,
        };
        // Slot 1 holds the same descriptor.
        for (i, word) in [desc.word0, desc.word1, 0, 0, desc.word4, desc.word5]
            .into_iter()
            .enumerate()
        {
            pm.write(i as u64 * 4, &word.to_le_bytes());
            pm.write(32 + i as u64 * 4, &word.to_le_bytes());
        }

        let rt = cache
            .find_or_create_texture(
                0x10000,
                get_info(&desc).0,
                TextureSearchFlags::NONE,
                Some(MultiRange::single(0x10000, SIZE)),
                0,
            )
            .expect("render target");
        let pixels: Vec<u8> = (0..SIZE).map(|i| (i % 251) as u8).collect();
        rt.with_host_texture(|h| h.expect("host").set_data(pixels.clone()));
        rt.signal_modified();
        let mut pool = TexturePool::new(Arc::clone(&ctx), Arc::clone(&pm), 0, 8);
        let sampled = pool.get(0, &mm, &mut cache).expect("slot 0");
        assert!(Arc::ptr_eq(&rt, &sampled));

        // Games rotate through pool slots. Finding the texture for a new one counts
        // as a use, even though it never goes through a slot that already holds it.
        for _ in 0..50 {
            ctx.advance_frame();
        }
        let rotated = pool.get(1, &mm, &mut cache).expect("slot 1");
        assert!(Arc::ptr_eq(&rt, &rotated));
        assert_eq!(rt.last_used_frame(), ctx.frame_number());

        // Used recently enough to be drawn to again soon.
        for _ in 1..SEVERE_READ_BACK_IDLE_FRAMES {
            ctx.advance_frame();
        }
        let trim = |cache: &mut TextureCache<MockRenderer>| {
            cache.trim_cold_textures(
                u64::MAX,
                ctx.frame_number(),
                &[SEVERE_PRESSURE_LIMITS],
                EvictionCause::Severe,
                false,
            )
        };
        assert_eq!(trim(&mut cache), 0);
        assert!(rt.cache_node().is_some());

        ctx.advance_frame();
        assert_eq!(trim(&mut cache), SIZE);
        assert!(rt.cache_node().is_none());
        assert_eq!(trim(&mut cache), 0, "already on its way out");

        let reloaded = pool.get(0, &mm, &mut cache).expect("slot 0");
        assert!(!Arc::ptr_eq(&rt, &reloaded));
        assert!(rt.is_disposed(), "the VRAM is free");
        let content = reloaded.with_host_texture(|h| h.expect("host").get_data());
        assert!(content == pixels, "content survived the round trip");
    }

    /// Render targets evicted over the cache's own budget stay tracked while a pool
    /// refers to them.
    #[test]
    fn textures_leaving_the_deletion_cache_stay_tracked_while_referenced() {
        let mut cache = make_cache();
        let tex = make_texture(0x1000, 0x20000);
        cache.lift(&tex);
        tex.increment_reference_count(); // e.g. a texture pool slot

        assert!(!cache.cache.remove(&tex, false));
        cache.adopt_orphans();
        assert_eq!(cache.sampler_lru.len(), 1);
        assert_eq!(cache.sampler_lru_bytes, 0x20000);

        // Rendering to it again puts the deletion cache in charge.
        cache.lift(&tex);
        cache.purge_untracked_entries();
        assert!(cache.sampler_lru.is_empty());
        assert_eq!(cache.sampler_lru_bytes, 0);

        // And back, exactly once.
        assert!(!cache.cache.remove(&tex, false));
        cache.adopt_orphans();
        cache.track_pooled(&tex);
        assert_eq!(cache.sampler_lru.len(), 1);
    }

    struct PressureMockRenderer {
        inner: crate::null_renderer::NullRenderer,
        used_mib: Arc<std::sync::atomic::AtomicU64>,
        budget_mib: Arc<std::sync::atomic::AtomicU64>,
        spill_bytes: Arc<std::sync::atomic::AtomicU64>,
        free_bytes: Arc<std::sync::atomic::AtomicU64>,
        /// How many textures were created for sampling, and for anything else.
        created: Arc<[std::sync::atomic::AtomicU64; 2]>,
    }

    impl ryujinx_graphics_gal::BackendRenderer for PressureMockRenderer {
        type Pipeline =
            <crate::null_renderer::NullRenderer as ryujinx_graphics_gal::BackendRenderer>::Pipeline;
        type Window =
            <crate::null_renderer::NullRenderer as ryujinx_graphics_gal::BackendRenderer>::Window;
        type Texture =
            <crate::null_renderer::NullRenderer as ryujinx_graphics_gal::BackendRenderer>::Texture;
        type Program =
            <crate::null_renderer::NullRenderer as ryujinx_graphics_gal::BackendRenderer>::Program;
        type Sampler =
            <crate::null_renderer::NullRenderer as ryujinx_graphics_gal::BackendRenderer>::Sampler;
        type CounterEvent = <crate::null_renderer::NullRenderer as ryujinx_graphics_gal::BackendRenderer>::CounterEvent;
        type ImageArray = <crate::null_renderer::NullRenderer as ryujinx_graphics_gal::BackendRenderer>::ImageArray;
        type TextureArray = <crate::null_renderer::NullRenderer as ryujinx_graphics_gal::BackendRenderer>::TextureArray;
        type InterruptAction = <crate::null_renderer::NullRenderer as ryujinx_graphics_gal::BackendRenderer>::InterruptAction;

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
        fn create_sampler(&self, info: ryujinx_graphics_gal::SamplerCreateInfo) -> Self::Sampler {
            self.inner.create_sampler(info)
        }
        fn create_texture(&self, info: ryujinx_graphics_gal::TextureCreateInfo) -> Self::Texture {
            self.created[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.create_texture(info)
        }
        fn create_sampled_texture(
            &self,
            info: ryujinx_graphics_gal::TextureCreateInfo,
        ) -> Self::Texture {
            self.created[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.create_texture(info)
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
            let budget_mib = self.budget_mib.load(std::sync::atomic::Ordering::Relaxed);
            let mut capabilities = self.inner.get_capabilities();
            capabilities.maximum_gpu_memory = capabilities
                .maximum_gpu_memory
                .max(budget_mib * 1024 * 1024);
            capabilities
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
        fn vram_usage_mib(&self) -> (u64, u64) {
            use std::sync::atomic::Ordering::Relaxed;
            (self.used_mib.load(Relaxed), self.budget_mib.load(Relaxed))
        }
        fn vram_spill_bytes(&self) -> u64 {
            self.spill_bytes.load(std::sync::atomic::Ordering::Relaxed)
        }
        fn vram_suballocator_free_bytes(&self) -> u64 {
            self.free_bytes.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    struct PressureHarness {
        cache: TextureCache<PressureMockRenderer>,
        ctx: Arc<crate::gpu_context::GpuContext<PressureMockRenderer>>,
        pm: Arc<crate::memory::PhysicalMemory>,
        used_mib: Arc<std::sync::atomic::AtomicU64>,
        spill_bytes: Arc<std::sync::atomic::AtomicU64>,
        free_bytes: Arc<std::sync::atomic::AtomicU64>,
        created: Arc<[std::sync::atomic::AtomicU64; 2]>,
    }

    impl PressureHarness {
        fn new(used_mib: u64, budget_mib: u64, spill_bytes: u64) -> Self {
            use std::sync::atomic::AtomicU64;

            let used = Arc::new(AtomicU64::new(used_mib));
            let spill = Arc::new(AtomicU64::new(spill_bytes));
            let free = Arc::new(AtomicU64::new(0));
            let created = Arc::new([const { AtomicU64::new(0) }; 2]);
            let renderer = PressureMockRenderer {
                inner: crate::null_renderer::NullRenderer,
                used_mib: Arc::clone(&used),
                budget_mib: Arc::new(AtomicU64::new(budget_mib)),
                spill_bytes: Arc::clone(&spill),
                free_bytes: Arc::clone(&free),
                created: Arc::clone(&created),
            };
            let ctx = Arc::new(crate::gpu_context::GpuContext::new(
                renderer,
                crate::graphics_config::GraphicsConfig::default(),
                ryujinx_common::configuration::DirtyHacks::default(),
            ));
            ctx.set_gpu_thread();
            let pm = Arc::new(make_test_physical_memory(0x10_0000));
            let cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
            Self {
                cache,
                ctx,
                pm,
                used_mib: used,
                spill_bytes: spill,
                free_bytes: free,
                created,
            }
        }

        fn insert_cold_rt(
            &mut self,
            address: u64,
            size_mib: i32,
            used_frame: u64,
        ) -> Arc<Texture<PressureMockRenderer>> {
            let tex = self.make_rgba8(address, size_mib);
            self.cache.lift(&tex);
            tex.touch_used_frame(used_frame);
            tex
        }

        /// A sampled texture that a texture pool keeps alive, last used in this frame.
        fn insert_pooled(
            &mut self,
            address: u64,
            size_mib: i32,
        ) -> Arc<Texture<PressureMockRenderer>> {
            let tex = self.make_rgba8(address, size_mib);
            tex.reprotect_without_upload();
            self.cache.track_sampled_texture(&tex);
            tex
        }

        fn make_rgba8(
            &mut self,
            address: u64,
            size_mib: i32,
        ) -> Arc<Texture<PressureMockRenderer>> {
            self.make_rgba8_with_memory(address, 0x1000, size_mib)
        }

        fn make_rgba8_with_memory(
            &mut self,
            address: u64,
            memory_size: u64,
            size_mib: i32,
        ) -> Arc<Texture<PressureMockRenderer>> {
            let width = 1024;
            let height = 256 * size_mib;
            let size_bytes = u64::try_from(size_mib).expect("positive MiB") * 1024 * 1024;
            let mut tex_info = info(width, height, 1, Target::Texture2D, rgba8());
            tex_info.gpu_address = address;
            tex_info.is_linear = true;
            tex_info.stride = width * 4;
            let tex = Texture::new(
                Arc::clone(&self.ctx),
                Arc::clone(&self.pm),
                tex_info,
                SizeInfo::new_linear(size_bytes as i32),
                MultiRange::single(address, memory_size),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            assert_eq!(tex.cache_accounting_size(), size_bytes);
            self.cache.add_to_index(&tex);
            tex
        }

        /// A 1024x1024 ASTC 4x4 texture (1 MiB) last used in frame 0.
        fn insert_cold_astc(&mut self, address: u64) -> Arc<Texture<PressureMockRenderer>> {
            let mut tex_info = info(
                1024,
                1024,
                1,
                Target::Texture2D,
                FormatInfo::new(Format::Astc4x4Unorm, 4, 4, 16, 4),
            );
            tex_info.gpu_address = address;
            let tex = Texture::new(
                Arc::clone(&self.ctx),
                Arc::clone(&self.pm),
                tex_info,
                SizeInfo::new_linear(1024 * 1024),
                MultiRange::single(address, 0x1000),
                TextureScaleMode::Blacklisted,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            self.cache.add_to_index(&tex);
            self.cache.lift(&tex);
            tex.touch_used_frame(0);
            tex
        }
    }

    /// Textures that spilled stay in system RAM, so making room for the ones that come
    /// next has to happen once for each spilled byte, not for as long as they exist.
    #[test]
    fn each_spilled_byte_is_only_made_room_for_once() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::{Duration, Instant};

        const MIB: u64 = 1024 * 1024;
        // Usage leaves enough headroom, so only the spill evicts anything.
        let mut h = PressureHarness::new(1000, 3214, 2 * MIB);
        let textures = [0x1000, 0x2000, 0x3000, 0x4000].map(|addr| h.insert_cold_rt(addr, 1, 0));
        let resident = || textures.iter().filter(|t| !t.is_disposed()).count();
        // Idle for longer than the limit while spilling (10), but not the normal one (16).
        for _ in 0..11 {
            h.ctx.advance_frame();
        }

        let t0 = Instant::now();
        h.cache.evict_for_vram_pressure_at(t0);
        assert_eq!(resident(), 2, "2 MiB spilled");
        // Neither the same spill nor a smaller one evicts more, however long it lasts.
        for spilled in [2 * MIB, MIB] {
            h.spill_bytes.store(spilled, Relaxed);
            for settle_times in 0..20 {
                h.cache
                    .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME * settle_times);
            }
            assert_eq!(resident(), 2);
        }

        // More of it does right away, and only as much as was added.
        h.spill_bytes.store(2 * MIB, Relaxed);
        h.cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME * 20 + Duration::from_millis(10));
        assert_eq!(resident(), 1);
    }

    /// Under severe pressure, a large texture that was in use a moment ago must not be
    /// picked while there are others that nobody needs anymore.
    #[test]
    fn severe_pressure_evicts_what_was_unused_for_longest_first() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;

        // Of 3294 MiB, 263 MiB (8%) + 32 MiB (1% slack) = 295 MiB goal.
        // Severe pressure starts at 96% / < 128 MiB free (3163 MiB).
        let mut h = PressureHarness::new(3164, 3294, 0);
        for _ in 0..250 {
            h.ctx.advance_frame();
        }
        // By size and age, the ones in use score more than twice as high.
        let unused: Vec<_> = (0..100)
            .map(|i| {
                let tex = h.insert_pooled(0x1000 + i * 0x1000, 4);
                tex.touch_used_frame(100);
                tex
            })
            .collect();
        let warm = h.insert_pooled(0x8_0000, 64);
        warm.touch_used_frame(150);
        assert!(is_severe_pressure(3164, 3294));

        let evictions = |h: &PressureHarness| h.cache.evictions.len();
        let t0 = Instant::now();
        h.cache.evict_for_vram_pressure_at(t0);
        let wanted_mib = vram_deficit_bytes(3164, 3294) / (1024 * 1024);
        assert_eq!(evictions(&h) as u64, wanted_mib.div_ceil(4));
        assert_eq!(warm.last_used_frame(), 150, "not evicted");
        let kept = unused.iter().filter(|tex| tex.last_used_frame() == 100);
        assert_eq!(kept.count(), 100 - evictions(&h));

        // It goes as well once there is nothing else.
        h.used_mib.store(3300, Relaxed);
        h.cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME_SEVERE);
        assert_eq!(evictions(&h), 101);
    }

    /// Reading back a render target stalls on the GPU, which is not worth it while there
    /// still is VRAM left and dropping other textures is enough.
    #[test]
    fn normal_pressure_drops_clean_textures_before_reading_back_drawn_ones() {
        use std::time::Instant;

        // 71 MiB are wanted with 3070 MiB in use (normal, clean-first), and 295 MiB
        // at budget 3294 MiB (severe over/at budget, readback allowed immediately).
        for (used_mib, size_mib, is_severe) in [(3070, 24, false), (3294, 52, true)] {
            let mut h = PressureHarness::new(used_mib, 3294, 0);
            assert_eq!(is_severe_pressure(used_mib, 3294), is_severe);
            for _ in 0..1000 {
                h.ctx.advance_frame();
            }
            // Unused for so long that it scores higher than the others.
            let drawn = h.insert_cold_rt(0x1000, size_mib, 0);
            drawn.signal_modified();
            drawn.touch_used_frame(0);
            assert!(drawn.is_gpu_modified());
            let clean: Vec<_> = (0..8)
                .map(|i| h.insert_cold_rt(0x2000 + i * 0x1000, size_mib, 980))
                .collect();
            let dropped = || clean.iter().filter(|t| t.is_disposed()).count();

            let now = Instant::now();
            h.cache.evict_for_vram_pressure_at(now);
            assert_eq!(drawn.is_disposed(), is_severe);
            assert_eq!(dropped(), if is_severe { 5 } else { 3 });

            // It goes as well once the others are not enough.
            for settle_times in 1..3 {
                h.cache
                    .evict_for_vram_pressure_at(now + TRIM_SETTLE_TIME * settle_times);
            }
            assert_eq!(dropped(), 8);
            assert!(drawn.is_disposed());
        }
    }

    #[test]
    fn lift_batch_keeps_all_of_its_textures_and_adopts_orphans_once() {
        const MIB: u64 = 1024 * 1024;
        let mut h = PressureHarness::new(0, 2048, 0);
        let old: Vec<_> = (0..64)
            .map(|i| h.insert_cold_rt(0x1000 * (i + 1), 8, 0))
            .collect();
        // Room for 48 of them, which is more than are kept in any case. Only set now, as
        // looking for textures to evict changes their order.
        h.cache.initialize(16 * 1024 * MIB);
        assert_eq!(h.cache.cache.max_cache_memory_usage(), 384 * MIB);
        for _ in 0..100 {
            h.ctx.advance_frame();
        }
        // The next ones to be evicted, some that are not in the cache yet, and one twice.
        let mut batch = old[..4].to_vec();
        batch.extend((0..4).map(|i| h.make_rgba8(0x1000 * (i + 0x80), 8)));
        batch.push(Arc::clone(&old[0]));
        // Texture pools still refer to two of the others.
        for texture in &old[4..6] {
            texture.increment_reference_count();
        }

        h.cache.lift_batch(&batch);
        for texture in &batch {
            assert!(!texture.is_disposed());
            assert!(texture.cache_node().is_some());
            assert_eq!(texture.reference_count(), 1);
            assert_eq!(texture.last_used_frame(), 100);
        }
        assert_eq!(h.cache.cache.len(), 48);
        assert_eq!(h.cache.cache.total_size(), 384 * MIB);
        let evicted = &old[4..24];
        assert!(evicted.iter().all(|t| t.cache_node().is_none()));
        assert_eq!(evicted.iter().filter(|t| t.is_disposed()).count(), 18);
        assert_eq!(h.cache.indexed_count(), 64 + 4 - 18);

        // The two are tracked, and nothing is left to adopt.
        assert!(h.cache.cache.take_orphans().is_empty());
        let tracked: Vec<_> = h
            .cache
            .sampler_lru
            .iter()
            .filter_map(|(weak, _)| weak.upgrade())
            .collect();
        assert_eq!(tracked.len(), 2);
        assert!(
            tracked
                .iter()
                .zip(&old[4..6])
                .all(|(a, b)| Arc::ptr_eq(a, b))
        );
        assert_eq!(h.cache.sampler_lru_bytes, 16 * MIB);

        // Host textures of disposed ones are gone, so they must not come back.
        assert!(old[6].is_disposed());
        h.cache.lift_batch(&old[6..7]);
        assert!(old[6].cache_node().is_none());
    }

    /// Trimming under severe pressure goes through multiple tiers of idle times,
    /// which must share a single per-trim readback cap (`SEVERE_MAX_FLUSH_COUNT_PER_TRIM`)
    /// across all tiers rather than granting the cap once per tier.
    #[test]
    fn severe_pressure_reads_back_within_shared_cross_tier_cap() {
        let mut h = PressureHarness::new(3040, 3294, 0);
        for _ in 0..400 {
            h.ctx.advance_frame();
        }
        // Ten that the first tier accepts, and ten that only the second one does.
        let mut drawn = Vec::new();
        for i in 0..20u64 {
            let tex = h.insert_cold_rt(0x1000 + i * 0x1000, 2, 0);
            tex.signal_modified();
            assert!(tex.is_gpu_modified());
            tex.touch_used_frame(if i < 10 { 0 } else { 250 });
            drawn.push(tex);
        }
        let dropped = h.insert_cold_rt(0x4_0000, 2, 0);
        let first = IdleLimits {
            render_target: 300,
            ..PRESSURE_LIMITS
        };

        let trim = |h: &mut PressureHarness| {
            h.cache.trim_cold_textures(
                u64::MAX,
                400,
                &[first, SEVERE_PRESSURE_LIMITS],
                EvictionCause::Severe,
                false,
            )
        };
        const MIB: u64 = 1024 * 1024;
        let evicted = |drawn: &[Arc<Texture<PressureMockRenderer>>]| {
            drawn
                .iter()
                .map(|t| t.cache_node().is_none())
                .collect::<Vec<_>>()
        };
        // 1 dropped clean texture + 16 readbacks (10 tier-1 + 6 tier-2) = 17 * 2 MiB.
        assert_eq!(
            trim(&mut h),
            (1 + SEVERE_MAX_FLUSH_COUNT_PER_TRIM as u64) * 2 * MIB
        );
        assert!(dropped.is_disposed());
        let after_first = evicted(&drawn);
        assert_eq!(
            after_first.iter().filter(|&&gone| gone).count(),
            SEVERE_MAX_FLUSH_COUNT_PER_TRIM
        );
        assert_eq!(
            after_first[..10],
            [true; 10],
            "all tier-1 textures go first"
        );
        assert_eq!(
            after_first[10..].iter().filter(|&&gone| gone).count(),
            SEVERE_MAX_FLUSH_COUNT_PER_TRIM - 10
        );

        // The remaining 4 tier-2 textures follow in the next trim.
        assert_eq!(trim(&mut h), 8 * MIB);
        assert_eq!(evicted(&drawn), [true; 20]);

        // Headroom also enforces its shared cross-tier cap (`8` RTs per trim).
        let mut hh = PressureHarness::new(3040, 3294, 0);
        for _ in 0..400 {
            hh.ctx.advance_frame();
        }
        let mut h_drawn = Vec::new();
        for i in 0..12u64 {
            let tex = hh.insert_cold_rt(0x1000 + i * 0x1000, 2, 0);
            tex.signal_modified();
            tex.touch_used_frame(if i < 6 { 0 } else { 250 });
            h_drawn.push(tex);
        }
        let freed = hh.cache.trim_cold_textures(
            u64::MAX,
            400,
            &[first, PRESSURE_LIMITS],
            EvictionCause::Headroom,
            true,
        );
        assert_eq!(freed, HEADROOM_MAX_FLUSH_COUNT_PER_TRIM as u64 * 2 * MIB);
        assert_eq!(
            h_drawn.iter().filter(|t| t.cache_node().is_none()).count(),
            HEADROOM_MAX_FLUSH_COUNT_PER_TRIM
        );
    }

    /// A texture that is needed every now and then must not be evicted and loaded again
    /// for as long as VRAM is scarce.
    #[test]
    fn textures_that_come_back_are_kept_for_longer() {
        use std::time::Instant;

        const IDLE: u64 = SEVERE_PRESSURE_LIMITS.sampled + 5;
        let mut h = PressureHarness::new(3164, 3294, 0);
        let mut now = Instant::now();
        let mut loads = 0;
        let mut tex = h.insert_pooled(0x1000, 4);
        for _ in 0..20 {
            for _ in 0..IDLE {
                h.ctx.advance_frame();
            }
            now += TRIM_SETTLE_TIME;
            h.cache.evict_for_vram_pressure_at(now);
            if tex.last_used_frame() == h.ctx.frame_number() {
                // Its pool drops it, and loads it again.
                h.cache.remove_texture_from_cache(&tex);
                tex = h.insert_pooled(0x1000, 4);
                loads += 1;
            }
            tex.touch_used_frame(h.ctx.frame_number());
        }
        assert_eq!(loads, 1, "IDLE frames are not enough the second time");
        assert_eq!(tex.eviction_reloads(), 1);

        // It is still evicted if it goes unused for longer than that.
        for _ in 0..2 * SEVERE_PRESSURE_LIMITS.sampled {
            h.ctx.advance_frame();
        }
        h.cache.evict_for_vram_pressure_at(now + TRIM_SETTLE_TIME);
        assert_eq!(tex.last_used_frame(), h.ctx.frame_number());
    }

    /// A large render target must not end up in system RAM because the usage before it
    /// is created looks fine.
    #[test]
    fn room_for_large_render_targets_is_made_before_creating_them() {
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        // 266 MiB are free, of which 257 have to stay so (8%). What is free in blocks
        // for small textures does not help a large target.
        let mut h = PressureHarness::new(2948, 3214, 0);
        h.free_bytes
            .store(1024 * MIB, std::sync::atomic::Ordering::Relaxed);
        let cold = h.insert_cold_rt(0x1000, 8, 0);
        for _ in 0..20 {
            h.ctx.advance_frame();
        }
        let now = Instant::now();
        let new_range = |size| MultiRange::single(0x10_0000, size);

        // Small ones are covered by the headroom, and sampled textures may spill.
        let upcoming = |h: &PressureHarness, size, is_sampler| {
            h.cache
                .upcoming_target_bytes(&new_range(size), is_sampler, TextureScaleMode::Eligible)
        };
        assert_eq!(upcoming(&h, MIB, false), 0);
        assert_eq!(upcoming(&h, 170 * MIB, true), 0);
        h.cache.make_room_at(now, 0);
        assert!(!cold.is_disposed());

        let bytes = upcoming(&h, 170 * MIB, false);
        assert_eq!(bytes, 170 * MIB);
        h.cache.make_room_at(now, bytes);
        assert!(cold.is_disposed());

        // A view of an existing texture takes no memory.
        let storage = h.make_rgba8(0x2000, 1);
        h.cache.textures.add(CachedTexture {
            texture: Arc::clone(&storage),
            range: new_range(170 * MIB),
        });
        assert_eq!(upcoming(&h, 170 * MIB, false), 0);
    }

    /// Render targets take a multiple of their guest memory at higher resolutions.
    #[test]
    fn upcoming_target_bytes_accounts_for_resolution_scale() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        let mut h = PressureHarness::new(0, 3214, 0);
        let upcoming = |h: &PressureHarness, size, is_sampler, scale_mode| {
            let range = MultiRange::single(0x10_0000, size);
            h.cache
                .upcoming_target_bytes(&range, is_sampler, scale_mode)
        };
        let (scaled, unscaled) = (TextureScaleMode::Scaled, TextureScaleMode::Blacklisted);
        for (scale, guest_mib, host_mib) in [
            (1.0, 16, 16),
            (1.5, 16, 36),
            (2.0, 16, 64),
            // Only large at that scale.
            (2.0, 8, 32),
            (1.0, 8, 0),
            (1.5, 4, 0),
            (0.5, 32, 0),
        ] {
            h.ctx.set_effective_res_scale(scale);
            let what = format!("{guest_mib} MiB at {scale}x");
            let size = guest_mib * MIB;
            assert_eq!(upcoming(&h, size, false, scaled), host_mib * MIB, "{what}");
            assert_eq!(upcoming(&h, size, true, scaled), 0, "{what}");
            // Compressed textures and others that are never scaled.
            let guest_bytes = if guest_mib >= 16 { size } else { 0 };
            assert_eq!(upcoming(&h, size, false, unscaled), guest_bytes, "{what}");
        }

        // It is what the host texture takes in the end.
        h.ctx.set_effective_res_scale(1.5);
        let target = info(2048, 2048, 1, Target::Texture2D, rgba8());
        let guest_size = target.calculate_size_info(0).total_size as u64;
        let texture = Texture::new(
            Arc::clone(&h.ctx),
            Arc::clone(&h.pm),
            target,
            SizeInfo::new_linear(guest_size as i32),
            MultiRange::single(0x1000, 0x1000),
            scaled,
        );
        texture.create_default_host_texture();
        assert_eq!(
            upcoming(&h, guest_size, false, scaled),
            texture.cache_accounting_size()
        );

        // 282 MiB are free, of which 257 have to stay so (8%). That is enough for the
        // guest size of 16 MiB, but not for the 36 MiB of the host texture.
        h.used_mib.store(3214 - 282, Relaxed);
        let cold = h.insert_cold_rt(0x1000, 8, 0);
        for _ in 0..20 {
            h.ctx.advance_frame();
        }
        for (scale_mode, is_evicted) in [(unscaled, false), (scaled, true)] {
            let bytes = upcoming(&h, 16 * MIB, false, scale_mode);
            h.cache.make_room_at(Instant::now(), bytes);
            assert_eq!(cold.is_disposed(), is_evicted, "{scale_mode:?}");
        }
    }

    /// What the reported usage lacks already must not be subtracted from it again.
    #[test]
    fn evictions_are_in_flight_until_the_usage_shows_them() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        let mut h = PressureHarness::new(3000, 3214, 0);
        let now = Instant::now();
        let in_flight = |h: &PressureHarness| h.cache.trim_in_flight.map(|trim| trim.bytes / MIB);

        h.cache.note_trim(now, 0, 3000);
        assert_eq!(in_flight(&h), None);
        h.cache.note_trim(now, 64 * MIB, 3000);
        assert_eq!(in_flight(&h), Some(64), "the usage does not show it yet");

        // Some was free before the last trim was over.
        h.used_mib.store(2990, Relaxed);
        h.cache.note_trim(now, 16 * MIB, 3000);
        assert_eq!(in_flight(&h), Some(70));

        // Later on, also after something else was allocated.
        for (used_mib, expected) in [
            (2990, Some(70)),
            (2970, Some(50)),
            (3010, Some(50)),
            (2980, Some(20)),
            (2900, None),
            (3000, None),
        ] {
            h.cache.settle_trims(used_mib);
            assert_eq!(in_flight(&h), expected, "{used_mib} MiB used");
        }
    }

    /// `s2_mkw` loads textures faster than evicted ones are gone, so that the usage goes
    /// up in steps. Evictions used to stay in flight unless it dropped below the lowest
    /// step, which held back the next ones: it went from 22.30 to 16.84 FPS.
    #[test]
    fn evictions_settle_while_textures_keep_being_loaded() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        let mut h = PressureHarness::new(2980, 3214, 0);
        let now = Instant::now();
        let in_flight = |h: &PressureHarness| {
            let trim = h.cache.trim_in_flight;
            trim.map(|trim| (trim.bytes / MIB, trim.used_mib))
        };
        let evict = |h: &mut PressureHarness, freed_mib: u64, used_mib| {
            h.used_mib.store(used_mib, Relaxed);
            h.cache.note_trim(now, freed_mib * MIB, used_mib);
        };

        evict(&mut h, 74, 2980);
        assert_eq!(in_flight(&h), Some((74, 2980)));
        // More was loaded by the time of the next trim.
        h.cache.settle_trims(3100);
        assert_eq!(in_flight(&h), Some((74, 3100)));
        evict(&mut h, 124, 3100);
        assert_eq!(in_flight(&h), Some((198, 3100)));

        // All of the second trim is gone, not just the 4 MiB below the first step.
        h.cache.settle_trims(2976);
        assert_eq!(in_flight(&h), Some((74, 2976)));

        // The rest is gone without the usage getting anywhere near as low.
        h.cache.settle_trims(3150);
        assert_eq!(in_flight(&h), Some((74, 3150)));
        h.cache.settle_trims(3076);
        assert_eq!(in_flight(&h), None);
    }

    /// A new scene fills VRAM up again before the settle time of the last trim is over.
    #[test]
    fn settled_evictions_do_not_hold_back_the_next_ones() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::{Duration, Instant};

        // 214 MiB are free, 268 less than the headroom of 482 MiB (15%). With the slack,
        // 332 MiB are wanted.
        let mut h = PressureHarness::new(3000, 3214, 0);
        let targets = [0x1000, 0x2000].map(|address| h.insert_cold_rt(address, 340, 0));
        for _ in 0..20 {
            h.ctx.advance_frame();
        }
        let evicted = |targets: &[Arc<Texture<PressureMockRenderer>>; 2]| {
            targets.iter().filter(|tex| tex.is_disposed()).count()
        };
        let mut now = Instant::now();
        let mut trim = |h: &mut PressureHarness, used_mib| {
            h.used_mib.store(used_mib, Relaxed);
            now += Duration::from_millis(50);
            h.cache.evict_for_vram_pressure_at(now);
        };
        trim(&mut h, 3000);
        assert_eq!(evicted(&targets), 1);
        trim(&mut h, 3000);
        assert_eq!(evicted(&targets), 1, "the memory is on its way");

        // It shows up, which is enough, but then the usage grows again.
        trim(&mut h, 3000 - 340);
        assert_eq!(evicted(&targets), 1);
        trim(&mut h, 3000);
        assert_eq!(evicted(&targets), 2);
    }

    /// `s2_mkw` had 595 MiB of live spill with enough VRAM left, and evicted textures
    /// that were needed again seconds later for the rest of the session.
    #[test]
    fn a_constant_spill_only_reclaims_what_was_unused_for_long() {
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        // 583 MiB are free, more than the headroom, so only the constant spill applies.
        let mut h = PressureHarness::new(2700, 3283, 595 * MIB);
        let t0 = Instant::now();
        // The spill grew before there was anything to evict.
        h.cache.evict_for_vram_pressure_at(t0);

        let astc = h.insert_cold_astc(0x1000);
        let target = h.insert_cold_rt(0x2000, 8, 0);
        for _ in 0..59 {
            h.ctx.advance_frame();
        }
        for settle_times in 1..20 {
            h.cache
                .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME * settle_times);
        }
        assert!(!target.is_disposed(), "used to be evicted after 4 frames");

        for _ in 0..TRIM_RETRY_FRAMES {
            h.ctx.advance_frame();
        }
        h.cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME * 20);
        assert!(target.is_disposed(), "unused for more than 60 frames");

        for _ in 0..600 {
            h.ctx.advance_frame();
        }
        h.cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME * 21);
        assert!(!astc.is_disposed(), "used to be evicted after 240 frames");
    }

    #[test]
    fn unpaid_spill_debt_expires_once_the_usage_is_up_to_date() {
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        for (budget_mib, expires) in [(3214, true), (0, false)] {
            let mut h = PressureHarness::new(1000, budget_mib, MIB);
            let t0 = Instant::now();
            h.cache.evict_for_vram_pressure_at(t0);
            assert_eq!(h.cache.spill_debt, Some((t0, MIB)), "nothing to evict");

            let texture = h.insert_cold_rt(0x1000, 1, 0);
            for _ in 0..TRIM_RETRY_FRAMES_SEVERE {
                h.ctx.advance_frame();
            }
            h.cache
                .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME_SEVERE);
            // Without a budget, the spill is all there is to go by.
            assert_eq!(!texture.is_disposed(), expires, "budget {budget_mib}");
        }
    }

    /// Exceeding the budget of sampled textures does not matter with enough free VRAM,
    /// and recent evictions count although the reported usage does not show them yet.
    #[test]
    fn sampler_budget_evictions_respect_the_trigger_and_pending_ones() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        let mut h = PressureHarness::new(2462, 3283, 0);
        h.cache.sampler_budget_bytes = 8 * MIB;
        let cold: Vec<_> = (1..=4).map(|i| h.insert_pooled(0x1000 * i, 64)).collect();
        // Evicting a pooled texture removes it from its pools.
        let evicted = || cold.iter().filter(|t| t.invalidated_sequence() > 0).count();
        for _ in 0..200 {
            h.ctx.advance_frame();
        }
        // 75% are used.
        h.insert_pooled(0x8000, 1);
        assert_eq!(evicted(), 0);

        // 1 MiB more, no matter how much is free in the blocks of the backend.
        h.used_mib.store(2463, Relaxed);
        h.free_bytes.store(1024 * MIB, Relaxed);
        for i in 0..5 {
            h.ctx.advance_frame();
            h.cache.evict_for_vram_pressure(0);
            h.insert_pooled(0x9000 + 0x1000 * i, 1);
            assert_eq!(evicted(), 1, "after {i} more frames");
        }

        // The usage never drops if as much is loaded meanwhile. There is no pressure
        // either, but the eviction must not count as pending forever.
        h.cache
            .evict_for_vram_pressure_at(Instant::now() + TRIM_SETTLE_TIME);
        h.ctx.advance_frame();
        h.insert_pooled(0xF000, 1);
        assert_eq!(evicted(), 2);
    }

    /// Making room for a new texture comes first, so the budget of sampled textures only
    /// has an effect if it applies while there still is enough headroom.
    #[test]
    fn sampler_budget_applies_before_the_headroom_is_used_up() {
        use crate::image::TextureSearchFlags;

        const MIB: u64 = 1024 * 1024;
        const BUDGET_MIB: u64 = 3270;
        for percent in [76, 80, 85, 90, 92] {
            let used_mib = BUDGET_MIB * percent / 100;
            assert_eq!(vram_deficit_bytes(used_mib, BUDGET_MIB), 0, "{percent}%");
            let mut h = PressureHarness::new(used_mib, BUDGET_MIB, 0);
            let cold = h.insert_pooled(0x1000, 64);
            h.cache.sampler_budget_bytes = 8 * MIB;
            for _ in 0..200 {
                h.ctx.advance_frame();
            }
            h.cache.evict_for_vram_pressure(0);
            assert_eq!(cold.invalidated_sequence(), 0, "{percent}%: no pressure");

            let mut tex_info = info(256, 256, 1, Target::Texture2D, rgba8());
            tex_info.gpu_address = 0x8_0000;
            let size = tex_info.calculate_size_info(0).total_size as u64;
            h.cache
                .find_or_create_texture(
                    tex_info.gpu_address,
                    tex_info,
                    TextureSearchFlags::FOR_SAMPLER,
                    Some(MultiRange::single(tex_info.gpu_address, size)),
                    0,
                )
                .expect("texture");
            assert!(cold.invalidated_sequence() > 0, "{percent}%: over budget");
        }
        // Even the last MiB before the headroom starts is covered.
        assert!(vram_deficit_bytes(BUDGET_MIB * 92 / 100 + 2, BUDGET_MIB) > 0);
    }

    #[test]
    fn sampled_textures_go_sooner_the_further_they_exceed_their_budget() {
        const BUDGET: u64 = 1000;
        let limits = |tracked| {
            let limits = sampler_budget_limits(tracked, BUDGET);
            assert_eq!(limits.render_target, limits.sampled);
            (limits.sampled, limits.astc)
        };
        assert_eq!(limits(1001), (90, 600));
        assert_eq!(limits(1250), (90, 600));
        assert_eq!(limits(1251), (30, 300));
        assert_eq!(limits(1500), (30, 300));
        assert_eq!(limits(1501), (30, 240));
        // `s2_mkw` on a GTX 1650.
        let limits = sampler_budget_limits(2069, 1439);
        assert_eq!((limits.sampled, limits.astc), (30, 300));
    }

    /// `s2_mkw` spilled several textures within a millisecond, and each of them evicted
    /// as much as the first one: 2,424 textures, of which nearly all were loaded again.
    #[test]
    fn a_growing_spill_does_not_repeat_evictions_that_are_in_flight() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::{Duration, Instant};

        const MIB: u64 = 1024 * 1024;
        // 173 MiB are wanted, including the slack; spilling trims cap per-spill
        // deficit to 64 MiB while severe trims cover the full 173 MiB deficit.
        let mut h = PressureHarness::new(3150, 3270, 0);
        assert_eq!(vram_deficit_bytes(3150, 3270), 173 * MIB);
        let targets: Vec<_> = (1..=30)
            .map(|i| h.insert_cold_rt(0x1000 * i, 50, 0))
            .collect();
        for _ in 0..20 {
            h.ctx.advance_frame();
        }
        let t0 = Instant::now();
        let mut trim = |spilled_mib: u64, millis| {
            h.spill_bytes.store(spilled_mib * MIB, Relaxed);
            h.cache
                .evict_for_vram_pressure_at(t0 + Duration::from_millis(millis));
            let evicted = targets.iter().filter(|tex| tex.is_disposed()).count();
            let in_flight = h.cache.trim_in_flight.map(|trim| trim.bytes / MIB);
            (evicted, in_flight)
        };
        assert_eq!(trim(10, 0), (2, Some(100)));
        // All in the same frame. Only what spilled in addition is made room for, and it
        // adds to what is in flight.
        assert_eq!(trim(20, 1), (3, Some(150)));
        // Once spill debt is cleared, severe pressure tops up the remaining 23 MiB deficit,
        // and repeats without new spill evict nothing while in-flight covers the deficit.
        assert_eq!(trim(20, 2), (4, Some(200)));
        assert_eq!(trim(20, 3), (4, Some(200)), "nothing new");
        assert_eq!(trim(140, 4), (7, Some(350)), "120 MiB more");
        assert_eq!(trim(141, 499), (8, Some(400)));
        // The usage should be up to date by now, and still is too high.
        assert_eq!(trim(141, 500), (12, Some(200)));
    }

    /// On a GTX 1650, 128 MiB of gaps in the blocks of the backend used to hide the usage
    /// until pressure was severe, so that nothing was evicted before textures spilled.
    #[test]
    fn small_cards_evict_before_severe_pressure_despite_free_space_in_blocks() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        const BUDGET_MIB: u64 = 3270;
        let severe = (0..BUDGET_MIB).find(|&used| is_severe_pressure(used, BUDGET_MIB));
        assert_eq!(severe, Some(3140));

        for (free_mib, expected) in [(0, 3010), (64, 3074), (128, 3138), (1024, 3138)] {
            let h = PressureHarness::new(0, BUDGET_MIB, 0);
            h.free_bytes.store(free_mib * MIB, Relaxed);
            let start = (0..BUDGET_MIB)
                .find(|&used| h.cache.headroom_deficit_bytes(used, BUDGET_MIB, 0) > 0);
            assert_eq!(start, Some(expected), "{free_mib} MiB free in blocks");
        }

        for (used_mib, is_evicted) in [(3137, false), (3138, true), (3139, true)] {
            let mut h = PressureHarness::new(used_mib, BUDGET_MIB, 0);
            h.free_bytes.store(128 * MIB, Relaxed);
            // Only old enough for `PRESSURE_LIMITS`, and not for a longer idle time.
            let cold = h.insert_cold_rt(0x1000, 8, 0);
            let astc = h.insert_cold_astc(0x2000);
            for _ in 0..PRESSURE_LIMITS.astc {
                h.ctx.advance_frame();
            }
            h.cache.evict_for_vram_pressure_at(Instant::now());
            assert_eq!(cold.is_disposed(), is_evicted, "{used_mib} MiB used");
            assert_eq!(astc.is_disposed(), is_evicted, "{used_mib} MiB used");
        }
    }

    /// Severe pressure uses a shorter settle window (`500ms` vs `1500ms`) for
    /// real frees, while using a longer exhaustion retry backoff (`24` vs `15`
    /// frames) to prevent reload storms when no cold textures remain.
    #[test]
    fn severe_trim_cadence_reacts_faster_than_normal_cadence() {
        use std::time::{Duration, Instant};

        const {
            assert!(TRIM_RETRY_FRAMES_SEVERE > TRIM_RETRY_FRAMES);
        }
        assert!(TRIM_SETTLE_TIME_SEVERE < TRIM_SETTLE_TIME);

        // 1. Settle-time comparison: normal pressure (777 / 1000 MiB -> 11 MiB deficit,
        //    not severe) waits 1500ms; severe pressure (873 / 1000 MiB -> 107 MiB deficit) 500ms.
        let mut normal = PressureHarness::new(777, 1000, 0);
        let n1 = normal.insert_cold_rt(0x1000, 42, 0);
        let n2 = normal.insert_cold_rt(0x2000, 42, 0);
        for _ in 0..PRESSURE_LIMITS.render_target {
            normal.ctx.advance_frame();
        }
        let t0 = Instant::now();
        normal.cache.evict_for_vram_pressure_at(t0);
        assert_eq!(
            usize::from(n1.is_disposed()) + usize::from(n2.is_disposed()),
            1
        );
        normal
            .cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME_SEVERE);
        assert_eq!(
            usize::from(n1.is_disposed()) + usize::from(n2.is_disposed()),
            1,
            "normal pressure must honor the full 1500ms settle window"
        );
        normal
            .cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME);
        assert!(n1.is_disposed() && n2.is_disposed());

        // 873 / 1000 MiB leaves 127 MiB (< 128) free with 224 MiB min headroom + 10 MiB slack -> 107 MiB deficit.
        let mut severe = PressureHarness::new(873, 1000, 0);
        let s1 = severe.insert_cold_rt(0x1000, 120, 0);
        let s2 = severe.insert_cold_rt(0x2000, 120, 0);
        for _ in 0..SEVERE_PRESSURE_LIMITS.render_target {
            severe.ctx.advance_frame();
        }
        severe.cache.evict_for_vram_pressure_at(t0);
        assert_eq!(
            usize::from(s1.is_disposed()) + usize::from(s2.is_disposed()),
            1
        );
        severe
            .cache
            .evict_for_vram_pressure_at(t0 + Duration::from_millis(499));
        assert_eq!(
            usize::from(s1.is_disposed()) + usize::from(s2.is_disposed()),
            1,
            "severe pressure still settles briefly before 500ms"
        );
        severe
            .cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME_SEVERE);
        assert!(
            s1.is_disposed() && s2.is_disposed(),
            "severe pressure must re-trim after 500ms"
        );

        // 2. Retry-frame comparison after exhaustion: 24 frames severe vs 15 frames normal.
        let mut normal_retry = PressureHarness::new(777, 1000, 0);
        normal_retry.ctx.advance_frame();
        normal_retry.cache.evict_for_vram_pressure_at(t0); // exhausted at frame 1
        let nr = normal_retry.insert_cold_rt(0x1000, 42, 0);
        for _ in 0..(TRIM_RETRY_FRAMES - 1) {
            normal_retry.ctx.advance_frame();
        }
        normal_retry
            .cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME);
        assert!(
            !nr.is_disposed(),
            "normal exhaustion must not retry before 15 frames"
        );
        normal_retry.ctx.advance_frame();
        normal_retry
            .cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME);
        assert!(nr.is_disposed(), "normal exhaustion retries at frame 15");

        // 873 / 1000 MiB leaves less than 128 MiB free, with a 107 MiB deficit.
        let mut severe_retry = PressureHarness::new(873, 1000, 0);
        severe_retry.cache.evict_for_vram_pressure_at(t0); // exhausted at frame 0
        let sr = severe_retry.insert_cold_rt(0x1000, 42, 0);
        for _ in 0..(TRIM_RETRY_FRAMES_SEVERE - 1) {
            severe_retry.ctx.advance_frame();
        }
        severe_retry
            .cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME_SEVERE);
        assert!(
            !sr.is_disposed(),
            "severe exhaustion must not retry before 24 frames"
        );
        severe_retry.ctx.advance_frame();
        severe_retry
            .cache
            .evict_for_vram_pressure_at(t0 + TRIM_SETTLE_TIME_SEVERE);
        assert!(sr.is_disposed(), "severe exhaustion retries at frame 24");
    }

    /// Gaps in the blocks of the backend count as used VRAM, although the next small
    /// textures fit into them. They are no reason to evict anything yet, but do not help
    /// once VRAM is nearly full or a large render target needs a block of its own.
    #[test]
    fn free_space_in_backend_blocks_only_counts_without_a_hurry() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        let is_evicted = |used_mib, free, spilled, upcoming| {
            let mut h = PressureHarness::new(used_mib, 3214, 0);
            h.free_bytes.store(free, Relaxed);
            h.spill_bytes.store(spilled, Relaxed);
            let cold = h.insert_cold_rt(0x1000, 8, 0);
            for _ in 0..20 {
                h.ctx.advance_frame();
            }
            h.cache.make_room_at(Instant::now(), upcoming);
            cold.is_disposed()
        };
        // 200 MiB are free, 57 less than the headroom of 257 MiB (8%).
        assert!(is_evicted(3014, 0, 0, 0));
        assert!(is_evicted(3014, 56 * MIB, 0, 0));
        assert!(!is_evicted(3014, 57 * MIB, 0, 0));
        // A target that is about to be created, or textures that spilled.
        assert!(is_evicted(2998, 256 * MIB, 0, 16 * MIB));
        assert!(is_evicted(3014, 256 * MIB, MIB, 0));
        // 96% used (exceeds the 128 MiB reusable cap) and 100% used (ignores reusable).
        assert!(is_evicted(3086, 256 * MIB, 0, 0));
        assert!(is_evicted(3214, 256 * MIB, 0, 0));
    }

    #[test]
    fn free_space_in_backend_blocks_covers_at_most_a_part_of_the_headroom() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;

        const MIB: u64 = 1024 * 1024;
        // 700 MiB are free. The goal is 1024 MiB, plus 256 MiB of slack.
        let mut h = PressureHarness::new(7300, 8000, 0);
        let deficit = |h: &PressureHarness, upcoming| {
            h.cache.headroom_deficit_bytes(7300, 8000, upcoming) / MIB
        };
        assert_eq!(deficit(&h, 0), 580);
        h.free_bytes.store(100 * MIB, Relaxed);
        assert_eq!(deficit(&h, 0), 480);
        assert_eq!(deficit(&h, 16 * MIB), 580);
        h.free_bytes.store(4096 * MIB, Relaxed);
        assert_eq!(deficit(&h, 0), 324);
        h.cache.spill_debt = Some((Instant::now(), MIB));
        assert_eq!(deficit(&h, 0), 580);
    }

    /// The backend has to know before it allocates the memory, not once the texture is
    /// tracked.
    #[test]
    fn textures_are_created_for_sampling_when_a_sampler_looks_them_up() {
        use crate::image::TextureSearchFlags;
        use std::sync::atomic::Ordering::Relaxed;

        let mut h = PressureHarness::new(0, 3214, 0);
        let mut find = |tex_info: TextureInfo, flags| {
            let address = tex_info.gpu_address;
            let size = tex_info.calculate_size_info(0).total_size as u64;
            let range = MultiRange::single(address, size);
            let texture = h
                .cache
                .find_or_create_texture(address, tex_info, flags, Some(range), 0)
                .expect("texture");
            let created = [0, 1].map(|kind| h.created[kind].swap(0, Relaxed));
            (texture, created)
        };
        let (sampler, other) = (TextureSearchFlags::FOR_SAMPLER, TextureSearchFlags::NONE);
        let base = info(64, 64, 1, Target::Texture2D, rgba8());

        let (texture, created) = find(base, sampler);
        assert_eq!(created, [1, 0], "nothing there yet");
        assert!(texture.is_sampler_owned());
        assert_eq!(find(base, sampler).1, [0, 0], "found again");

        // Overlapping textures that are no views of each other.
        let mut wide = base;
        wide.width = 128;
        let (texture, created) = find(wide, other);
        assert_eq!(created, [0, 1]);
        assert!(!texture.is_sampler_owned());
        let mut tall = base;
        tall.height = 128;
        let (texture, created) = find(tall, sampler);
        assert_eq!(created, [1, 0]);
        assert!(texture.is_sampler_owned());

        // Samplers need the exact width, so this one gets a copy of the target.
        let mut target = base;
        target.gpu_address = 0x8_0000;
        assert_eq!(find(target, other).1, [0, 1]);
        let mut narrow = target;
        narrow.width = 60;
        let (texture, created) = find(narrow, sampler);
        assert_eq!(created, [1, 0]);
        assert!(texture.is_sampler_owned());
        assert!(!texture.is_view());
    }

    /// Textures for DMA copies, whose GPU addresses are the same as the physical ones.
    struct DmaHarness<R: Renderer + 'static> {
        cache: TextureCache<R>,
        mm: crate::memory::MemoryManager,
    }

    impl<R: Renderer + 'static> DmaHarness<R> {
        fn new(ctx: crate::gpu_context::GpuContext<R>) -> Self {
            ctx.set_gpu_thread();
            let pm = Arc::new(make_test_physical_memory(0x10000));
            let mm = crate::memory::MemoryManager::new(Box::new(Arc::clone(&pm)));
            mm.map(0x1000, 0x1000, 0xF000, crate::memory::PteKind::Pitch);
            Self {
                cache: TextureCache::new(Arc::new(ctx), pm),
                mm,
            }
        }

        fn add(&mut self, tex_info: TextureInfo) -> Arc<Texture<R>> {
            let address = tex_info.gpu_address;
            let size = tex_info.calculate_size_info(0).total_size as u64;
            self.cache
                .find_or_create_texture(
                    address,
                    tex_info,
                    crate::image::TextureSearchFlags::NONE,
                    Some(MultiRange::single(address, size)),
                    0,
                )
                .expect("texture")
        }

        /// The texture and level to upload to for a copy of `rows` rows of `row_bytes`
        /// bytes to block-linear memory.
        fn find_upload(
            &self,
            address: u64,
            row_bytes: i32,
            rows: i32,
            gob_y: i32,
        ) -> Option<(Arc<Texture<R>>, i32)> {
            self.cache.find_texture_for_dma_upload(
                &self.mm, address, 1, 0, rows, row_bytes, rows, false, gob_y, 1,
            )
        }

        /// Whether the same copy finds a texture to use for more than uploads.
        fn finds_whole(&self, address: u64, row_bytes: i32, rows: i32, gob_y: i32) -> bool {
            self.cache
                .find_texture_for_dma(
                    &self.mm, address, 1, 0, rows, row_bytes, rows, false, gob_y, 1,
                )
                .is_some()
        }
    }

    /// The renderer supports all of the compressed formats.
    fn dma_harness() -> DmaHarness<crate::null_renderer::NullRenderer> {
        DmaHarness::new(crate::gpu_context::GpuContext::new(
            crate::null_renderer::NullRenderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ))
    }

    #[test]
    fn dma_uploads_find_the_level_that_they_fill() {
        let mut h = dma_harness();
        let mut chain = info(64, 64, 3, Target::Texture2D, rgba8());
        chain.gob_blocks_in_y = 4;
        let sizes = chain.calculate_size_info(0);
        let address = |level| 0x1000 + sizes.get_mip_offset(level) as u64;
        let tex = h.add(chain);

        // The last level is only 2 GOBs tall, so its blocks are not any taller.
        for (level, row_bytes, rows, gob_y) in [(0, 256, 64, 4), (1, 128, 32, 4), (2, 64, 16, 2)] {
            let (found, found_level) = h
                .find_upload(address(level), row_bytes, rows, gob_y)
                .expect("level");
            assert!(Arc::ptr_eq(&found, &tex));
            assert_eq!(found_level, level);
            assert!(!h.finds_whole(address(level), row_bytes, rows, gob_y));
        }

        for (what, address, row_bytes, rows, gob_y) in [
            ("size of another level", address(1), 256, 64, 4),
            ("some of the columns", address(1), 64, 32, 4),
            ("some of the rows", address(1), 128, 16, 4),
            ("another layout", address(1), 128, 32, 2),
            ("blocks of the first level", address(2), 64, 16, 4),
            ("start inside of a level", address(1) + 0x200, 128, 32, 4),
        ] {
            let found = h.find_upload(address, row_bytes, rows, gob_y);
            assert!(found.is_none(), "{what}");
        }
    }

    #[test]
    fn dma_uploads_prefer_the_texture_that_they_fill() {
        let mut h = dma_harness();
        h.add(info(64, 64, 3, Target::Texture2D, rgba8()));
        let whole = h.add(info(64, 64, 1, Target::Texture2D, rgba8()));

        let (found, level) = h.find_upload(0x1000, 256, 64, 1).expect("texture");
        assert!(Arc::ptr_eq(&found, &whole));
        assert_eq!(level, 0);
        assert!(h.finds_whole(0x1000, 256, 64, 1));
    }

    #[test]
    fn dma_uploads_leave_out_textures_with_several_layers() {
        let mut h = dma_harness();
        let mut layers = info(64, 64, 1, Target::Texture2DArray, rgba8());
        layers.depth_or_layers = 2;
        h.add(layers);
        assert!(h.find_upload(0x1000, 256, 64, 1).is_none());
    }

    #[test]
    fn dma_uploads_count_the_blocks_of_compressed_textures() {
        let mut h = dma_harness();
        // 16x16 blocks, of which the last ones are not used completely.
        let tex = h.add(info(62, 61, 1, Target::Texture2D, bc1()));

        let (found, level) = h.find_upload(0x1000, 128, 16, 1).expect("texture");
        assert!(Arc::ptr_eq(&found, &tex));
        assert_eq!(level, 0);
        assert!(!h.finds_whole(0x1000, 128, 16, 1));
        for (row_bytes, rows) in [(128, 15), (120, 16), (128, 61), (496, 16)] {
            assert!(h.find_upload(0x1000, row_bytes, rows, 1).is_none());
        }
    }

    /// Guest memory never gets the data of an upload if it is not flushed later.
    #[test]
    fn dma_uploads_leave_out_textures_that_cannot_be_flushed() {
        // Has to decode compressed textures.
        let mut h = DmaHarness::new(make_test_gpu_context());
        h.add(info(64, 64, 1, Target::Texture2D, bc1()));
        assert!(h.find_upload(0x1000, 128, 16, 1).is_none());
    }

    #[test]
    fn dma_subrects_find_the_layer_and_level_that_contain_them() {
        let mut h = dma_harness();
        let mut layers = info(64, 64, 2, Target::Texture2DArray, rgba8());
        layers.depth_or_layers = 2;
        layers.gob_blocks_in_y = 4;
        let sizes = layers.calculate_size_info(0);
        let address =
            |layer, level| 0x1000 + (sizes.layer_size * layer + sizes.get_mip_offset(level)) as u64;
        let tex = h.add(layers);

        let first = DmaSubrect {
            surface_width: 256,
            gob_blocks_in_y: 4,
            gob_blocks_in_z: 1,
            x: 0,
            y: 0,
            width: 256,
            height: 64,
        };
        let second = DmaSubrect {
            surface_width: 128,
            width: 128,
            height: 32,
            ..first
        };
        let find = |address, rect| h.cache.find_texture_for_dma_subrect(&h.mm, address, &rect);
        for layer in 0..2 {
            for (level, whole) in [(0, first), (1, second)] {
                let corner = DmaSubrect {
                    x: whole.width - 12,
                    y: whole.height - 5,
                    width: 12,
                    height: 5,
                    ..whole
                };
                for rect in [whole, corner] {
                    let (found, found_layer, found_level) =
                        find(address(layer, level), rect).expect("texture");
                    assert!(Arc::ptr_eq(&found, &tex));
                    assert_eq!((found_layer, found_level), (layer, level));
                }

                let mut wide = whole;
                wide.x = 4;
                let mut tall = whole;
                tall.y = 1;
                let mut empty = whole;
                empty.width = 0;
                let mut other_layout = whole;
                other_layout.gob_blocks_in_y = 2;
                let mut other_stride = whole;
                other_stride.surface_width += 1;
                for rect in [wide, tall, empty, other_layout, other_stride] {
                    let found = find(address(layer, level), rect);
                    assert!(found.is_none(), "{rect:?}");
                }
            }
        }
        assert!(find(address(0, 0) + 0x200, first).is_none(), "not a start");
        assert!(find(address(0, 1), first).is_none(), "another level");
    }

    #[test]
    fn dma_subrects_leave_out_textures_that_they_cannot_be_copied_to() {
        let rect = DmaSubrect {
            surface_width: 256,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            x: 16,
            y: 8,
            width: 32,
            height: 4,
        };
        let is_found = |tex_info| {
            let mut h = dma_harness();
            h.add(tex_info);
            h.cache
                .find_texture_for_dma_subrect(&h.mm, 0x1000, &rect)
                .is_some()
        };
        let base = info(64, 64, 1, Target::Texture2D, rgba8());
        assert!(is_found(base));

        let mut linear = base;
        linear.is_linear = true;
        linear.stride = 256;
        let mut multisampled = base;
        multisampled.samples_in_x = 2;
        let mut volume = base;
        volume.target = Target::Texture3D;
        let mut depth = base;
        depth.format_info = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);
        let mut compressed = base;
        compressed.width = 128;
        compressed.height = 256;
        compressed.format_info = bc1();
        for tex_info in [linear, multisampled, volume, depth, compressed] {
            assert!(!is_found(tex_info), "{tex_info:?}");
        }
    }

    #[test]
    fn dma_subrects_are_ambiguous_with_different_storages() {
        let mut h = dma_harness();
        let base = info(64, 64, 1, Target::Texture2D, rgba8());
        let size = base.calculate_size_info(0).total_size as u64;
        let tex = h.add(base);
        let rect = DmaSubrect {
            surface_width: 256,
            gob_blocks_in_y: 1,
            gob_blocks_in_z: 1,
            x: 0,
            y: 0,
            width: 16,
            height: 4,
        };
        let is_found = |h: &DmaHarness<_>| {
            h.cache
                .find_texture_for_dma_subrect(&h.mm, 0x1000, &rect)
                .is_some()
        };
        assert!(is_found(&h));
        assert!(!h.cache.has_overlap_beside(&tex, 0x1000, size));

        // Equally many GOBs per row, but no view of the first one.
        let mut other = base;
        other.width = 32;
        other.format_info = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let other = h.add(other);
        assert!(!Arc::ptr_eq(&other.storage_texture(), &tex));
        assert!(!is_found(&h));
        assert!(h.cache.has_overlap_beside(&tex, 0x1000, size));
        assert!(!h.cache.has_overlap_beside(&tex, 0x1000 + size, size));
    }

    #[test]
    fn dma_matches_are_ambiguous_with_different_textures() {
        let [first, second] = [0x1000, 0x2000].map(|address| make_texture(address, 0x1000));
        let mut matched = DmaMatch::Missing;
        for _ in 0..2 {
            matched.add(&first, 1, Arc::ptr_eq);
            assert!(matches!(&matched, DmaMatch::Unique(tex, 1) if Arc::ptr_eq(tex, &first)));
        }
        for tex in [&second, &first] {
            matched.add(tex, 1, Arc::ptr_eq);
            assert!(matches!(matched, DmaMatch::Ambiguous));
        }
    }

    #[test]
    fn tbo_reuse_cache_hits_evicts_lru_cleans_unmap_and_preserves_invalidation_gen() {
        use super::TboReuseCache;
        use crate::image::TextureSearchFlags;
        use crate::image::texture::global_texture_invalidate_gen;

        let mut h = dma_harness();
        h.cache.tbo_reuse = TboReuseCache::new(2);

        let make_tbo = |cache: &mut TextureCache<_>, pa: u64, va: u64| {
            let mut tbo_info = info(64, 1, 1, Target::TextureBuffer, rgba8());
            tbo_info.gpu_address = va;
            tbo_info.is_linear = true;
            tbo_info.stride = 0;
            let range = MultiRange::single(pa, 256);
            let tex = cache
                .find_or_create_texture(
                    pa,
                    tbo_info,
                    TextureSearchFlags::FOR_SAMPLER,
                    Some(range),
                    0,
                )
                .expect("create TBO");
            tex.increment_reference_count();
            (tex, tbo_info)
        };

        let gen_before = h.cache.generation();
        let inv_before = global_texture_invalidate_gen();
        let bucket_before = h.cache.generation_for_64m_bucket(0x1000);

        let (t1, info1) = make_tbo(&mut h.cache, 0x1000, 0x10_1000);
        assert_eq!(h.cache.generation(), gen_before);
        assert_eq!(h.cache.generation_for_64m_bucket(0x1000), bucket_before);
        assert!(!h.cache.has_overlap_range(0x1000, 256));

        // Lifting `t1` keeps it alive in `tbo_reuse` after its pool ref drops.
        h.cache.lift_tbo(&t1);
        assert!(!t1.decrement_reference_count_for_tbo_evict());
        assert!(!t1.is_disposed());
        assert_eq!(h.cache.tbo_reuse_len(), 1);
        assert_eq!(global_texture_invalidate_gen(), inv_before);

        // Matching lookup hits the dormant TBO without recreating it, and
        // promoting transfers it back to active ownership cleanly.
        let hit = h
            .cache
            .find_matching_texture(
                0x1000,
                &info1,
                TextureSearchFlags::FOR_SAMPLER,
                Some(&MultiRange::single(0x1000, 256)),
            )
            .expect("TBO reuse cache hit");
        assert!(Arc::ptr_eq(&hit, &t1));
        hit.increment_reference_count();
        h.cache.promote_tbo_from_reuse(&hit);
        assert_eq!(h.cache.tbo_reuse_len(), 0);
        assert!(!hit.is_in_tbo_reuse_cache());
        assert!(!hit.is_disposed());

        // Re-lift `t1`, then add + lift `t2` and `t3` to exceed cap=2 -> `t1`
        // (oldest LRU) is evicted & disposed WITHOUT bumping `global_texture_invalidate_gen`.
        h.cache.lift_tbo(&t1);
        assert!(!t1.decrement_reference_count_for_tbo_evict());
        let (t2, _info2) = make_tbo(&mut h.cache, 0x2000, 0x10_2000);
        h.cache.lift_tbo(&t2);
        assert!(!t2.decrement_reference_count_for_tbo_evict());
        let (t3, _info3) = make_tbo(&mut h.cache, 0x3000, 0x10_3000);
        h.cache.lift_tbo(&t3);
        assert!(!t3.decrement_reference_count_for_tbo_evict());

        assert_eq!(h.cache.tbo_reuse_len(), 2);
        assert!(t1.is_disposed(), "oldest TBO must be evicted at cap");
        assert!(!t2.is_disposed());
        assert!(!t3.is_disposed());
        assert_eq!(
            global_texture_invalidate_gen(),
            inv_before,
            "standalone TBO add/lift/evict must not bump global_texture_invalidate_gen",
        );

        // Unmapping `t2`'s range evicts and disposes `t2` while leaving `t3`.
        let _ = h
            .cache
            .memory_unmapped_handler(&MultiRange::single(0x2000, 0x1000));
        assert!(t2.is_disposed());
        assert!(!t3.is_disposed());
        assert_eq!(h.cache.tbo_reuse_len(), 1);
    }

    #[test]
    fn pressure_limits_tighten_strictly_across_tiers_and_evict_superseded_pooled_rt() {
        use super::SPILL_PRESSURE_LIMITS;

        const {
            assert!(SEVERE_PRESSURE_LIMITS.render_target < PRESSURE_LIMITS.render_target);
            assert!(SEVERE_PRESSURE_LIMITS.sampled < PRESSURE_LIMITS.sampled);
            assert!(SEVERE_PRESSURE_LIMITS.astc < PRESSURE_LIMITS.astc);
            assert!(SPILL_PRESSURE_LIMITS.render_target < SEVERE_PRESSURE_LIMITS.render_target);
            assert!(SPILL_PRESSURE_LIMITS.sampled < SEVERE_PRESSURE_LIMITS.sampled);
            assert!(SPILL_PRESSURE_LIMITS.astc < SEVERE_PRESSURE_LIMITS.astc);
            assert!(SPILL_PRESSURE_LIMITS.sampled >= 85);
            assert!(SPILL_PRESSURE_LIMITS.astc >= 480);
            assert!(PRESSURE_LIMITS.max_reload_doublings == 3);
            assert!(SEVERE_PRESSURE_LIMITS.max_reload_doublings == 3);
            assert!(SPILL_PRESSURE_LIMITS.max_reload_doublings == 3);
        }

        // A pooled (cache_node().is_none()) GPU-modified RT superseded by a newer
        // live texture over the same range must evict cleanly without readback.
        let mut h = PressureHarness::new(3040, 3294, 0);
        let old_rt = h.make_rgba8(0x1000, 4);
        old_rt.signal_modified();
        old_rt.touch_used_frame(0);
        h.cache.track_pooled(&old_rt);
        assert!(old_rt.cache_node().is_none());
        assert!(old_rt.is_gpu_modified());

        h.ctx.advance_frame();
        let newer = h.make_rgba8(0x1000, 4);
        newer.touch_used_frame(h.ctx.frame_number());
        assert!(
            h.cache.superseded_state(&old_rt) == Superseded::No,
            "read-only overlapping texture must not supersede a GPU-modified RT"
        );
        newer.signal_modified();
        assert_eq!(h.cache.superseded_state(&old_rt), Superseded::Fully);

        for _ in 0..SEVERE_PRESSURE_LIMITS.render_target {
            h.ctx.advance_frame();
        }
        newer.touch_used_frame(h.ctx.frame_number());
        let freed = h.cache.trim_cold_textures(
            u64::MAX,
            h.ctx.frame_number(),
            &[SEVERE_PRESSURE_LIMITS],
            EvictionCause::Severe,
            false,
        );
        assert_eq!(freed, 4 * 1024 * 1024);
        assert!(
            !old_rt.is_gpu_modified(),
            "superseded RT must discard modified state without readback"
        );
    }

    /// Superseded `D32Float`, `R16G16B16A16Float`, and `R11G11B10Float` RTs — both
    /// still inside `AutoDeleteCache` (`cache_node().is_some()`) and pooled
    /// (`cache_node().is_none()`), including multi-range scattered pages and
    /// reused older-UID targets — must drop with zero readback and zero trim cap.
    #[test]
    fn superseded_cached_and_pooled_depth_and_float_rts_drop_without_readback_or_cap() {
        use ryujinx_memory::range::MemoryRange;

        const MIB: u64 = 1024 * 1024;
        let mut h = PressureHarness::new(3040, 3294, 0);

        let make_rt = |h: &mut PressureHarness,
                       range: MultiRange,
                       size_mib: i32,
                       format_info: FormatInfo,
                       in_cache: bool| {
            let size_bytes = u64::try_from(size_mib).unwrap() * MIB;
            let mut tex_info = info(1024, 256 * size_mib, 1, Target::Texture2D, format_info);
            tex_info.gpu_address = range.base_address();
            let tex = Texture::new(
                Arc::clone(&h.ctx),
                Arc::clone(&h.pm),
                tex_info,
                SizeInfo::new_linear(size_bytes as i32),
                range,
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            h.cache.add_to_index(&tex);
            if in_cache {
                h.cache.lift(&tex);
            } else {
                h.cache.track_pooled(&tex);
            }
            tex
        };

        let d32 = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);
        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let r11g11b10f = FormatInfo::new(Format::R11G11B10Float, 1, 1, 4, 3);

        // 1. 20 cached (`cache_node().is_some()`) superseded depth/float RTs exceed
        //    `SEVERE_MAX_FLUSH_COUNT_PER_TRIM` (16) and must ALL drop in one trim
        //    after `MIN_PRESSURE_IDLE_FRAMES` with zero readback.
        let mut old_cached = Vec::new();
        let mut live_newer = Vec::new();
        for i in 0..20u64 {
            let base = 0x1_0000 + i * 0x2000;
            let range = if i % 4 == 0 {
                // Non-contiguous multi-range RT (common on Switch / Switch 2).
                MultiRange::new(vec![
                    MemoryRange::new(base, 0x1000),
                    MemoryRange::new(base + 0x1000, 0x1000),
                ])
            } else {
                MultiRange::single(base, 0x1000)
            };
            let fmt = match i % 3 {
                0 => d32,
                1 => rgba16f,
                _ => r11g11b10f,
            };
            let old = make_rt(&mut h, range.clone(), 4, fmt, true);
            old.signal_modified();
            old.touch_used_frame(0);
            assert!(old.cache_node().is_some());
            old_cached.push(old);

            let newer_fmt = match (i + 1) % 3 {
                0 => d32,
                1 => rgba16f,
                _ => r11g11b10f,
            };
            let newer = make_rt(&mut h, range, 4, newer_fmt, true);
            newer.signal_modified();
            live_newer.push(newer);
        }

        // 2. Older-UID RT reused to overwrite a younger-UID RT at the same range.
        let reused_older = make_rt(
            &mut h,
            MultiRange::single(0x9_0000, 0x1000),
            4,
            rgba16f,
            true,
        );
        reused_older.signal_modified();
        reused_older.touch_used_frame(0);

        let overwritten_younger =
            make_rt(&mut h, MultiRange::single(0x9_0000, 0x1000), 4, d32, true);
        overwritten_younger.signal_modified();
        overwritten_younger.touch_used_frame(1);

        for _ in 0..10 {
            h.ctx.advance_frame();
        }
        let now_frame = h.ctx.frame_number();
        for tex in &live_newer {
            tex.touch_used_frame(now_frame);
        }
        reused_older.signal_modified();
        reused_older.touch_used_frame(now_frame);

        assert!(
            old_cached
                .iter()
                .all(|t| h.cache.superseded_state(t) == Superseded::Fully),
            "all cached D32Float/R16G16B16A16Float/R11G11B10Float RTs must be recognized as superseded"
        );
        assert!(
            h.cache.superseded_state(&overwritten_younger) == Superseded::Fully,
            "reused older-UID RT written more recently must supersede younger-UID RT"
        );
        assert!(
            h.cache.superseded_state(&reused_older) == Superseded::No,
            "most recently GPU-modified RT must never be treated as superseded"
        );

        let sentinel = vec![0xA5u8; 0x1000];
        h.pm.write(0x1_0000, &sentinel);
        let expected_freed: u64 = old_cached
            .iter()
            .chain(std::iter::once(&overwritten_younger))
            .map(|t| t.cache_accounting_size())
            .sum();
        let freed = h.cache.trim_cold_textures(
            u64::MAX,
            now_frame,
            &[SEVERE_PRESSURE_LIMITS],
            EvictionCause::Severe,
            false,
        );
        assert_eq!(
            freed, expected_freed,
            "all 21 superseded cached RTs (> 16 readback cap) must drop in one trim"
        );
        assert!(
            old_cached
                .iter()
                .all(|t| t.is_disposed() && !t.is_gpu_modified())
        );
        assert!(overwritten_younger.is_disposed() && !overwritten_younger.is_gpu_modified());
        assert!(live_newer.iter().all(|t| !t.is_disposed()));
        assert!(!reused_older.is_disposed());
        let mut after_guest = vec![0u8; 0x1000];
        h.pm.read_bytes(0x1_0000, &mut after_guest);
        assert_eq!(
            after_guest, sentinel,
            "superseded RTs must not read back stale VRAM over guest RAM"
        );

        // 3. Same-batch safety: when a larger newer cold RT (`B`) and a smaller
        //    superseded RT (`A`) are BOTH selected in the same trim (`B` scores
        //    higher than `A` and evicts first), `A` must STILL discard cleanly
        //    without reading back stale data after `B` is removed from the index.
        let mut h_batch = PressureHarness::new(3040, 3294, 0);
        let small_old = make_rt(
            &mut h_batch,
            MultiRange::single(0x2_0000, 0x1000),
            2,
            d32,
            true,
        );
        small_old.signal_modified();
        small_old.touch_used_frame(0);

        let large_newer = make_rt(
            &mut h_batch,
            MultiRange::single(0x2_0000, 0x1000),
            32,
            rgba16f,
            true,
        );
        large_newer.signal_modified();
        large_newer.touch_used_frame(1);

        let batch_frame = 200;
        let expected_batch =
            small_old.cache_accounting_size() + large_newer.cache_accounting_size();
        let batch_freed = h_batch.cache.trim_cold_textures(
            u64::MAX,
            batch_frame,
            &[SEVERE_PRESSURE_LIMITS],
            EvictionCause::Severe,
            false,
        );
        assert_eq!(batch_freed, expected_batch);
        assert!(small_old.is_disposed() && !small_old.is_gpu_modified());
        assert!(large_newer.is_disposed());
    }

    /// Regression test for the Wave 21.67 `s2_oot` direct-bindless reload death spiral:
    /// `EvictionCause::Spill` must keep `direct_bindless_min_idle: None` so live
    /// `direct_bindless_pinned` slots are never evicted via `remove_from_pools()`
    /// (which previously caused `scan_populated_direct_ref_presynced` to immediately
    /// re-materialize 92.5% of evicted textures on the next draw), while cold
    /// non-pinned pooled RTs DO drain once idle >= `SPILL_READ_BACK_IDLE_FRAMES`.
    #[test]
    fn spill_trim_never_evicts_direct_bindless_pinned_while_draining_cold_pooled_rts() {
        const MIB: u64 = 1024 * 1024;
        let mut h = PressureHarness::new(3294, 3294, 128 * MIB);

        let bindless_clean = h.insert_pooled(0x1000, 16);
        bindless_clean.increment_pool_reference(0x9000, 1, 0x1000, std::sync::Weak::new());
        bindless_clean.inc_direct_bindless_ref();
        bindless_clean.touch_used_frame(0);

        let bindless_mod = h.make_rgba8(0x2000, 16);
        bindless_mod.signal_modified();
        bindless_mod.increment_pool_reference(0x9000, 2, 0x2000, std::sync::Weak::new());
        bindless_mod.inc_direct_bindless_ref();
        bindless_mod.touch_used_frame(0);
        h.cache.track_pooled(&bindless_mod);

        // Even a superseded direct-bindless-pinned RT must stay pinned so live
        // bindless descriptor array slots are never left dangling.
        let newer_at_2000 = h.make_rgba8(0x2000, 16);
        newer_at_2000.signal_modified();
        h.cache.lift(&newer_at_2000);

        let cold_pooled_rt = h.make_rgba8(0x4000, 8);
        cold_pooled_rt.signal_modified();
        cold_pooled_rt.touch_used_frame(0);
        h.cache.track_pooled(&cold_pooled_rt);
        assert!(cold_pooled_rt.cache_node().is_none());

        // Before `SPILL_READ_BACK_IDLE_FRAMES` (45), `cold_pooled_rt` and clean
        // sampled `bindless_clean` stay resident, while superseded `bindless_mod`
        // (age = 44 >= 8) stubs in-place to a 0-RAM 1x1x1 placeholder WITHOUT
        // calling `remove_from_pools()` or disposing the slot.
        for _ in 0..(SPILL_READ_BACK_IDLE_FRAMES - 1) {
            h.ctx.advance_frame();
        }
        newer_at_2000.touch_used_frame(h.ctx.frame_number());
        let freed_before = h.cache.trim_cold_textures(
            u64::MAX,
            h.ctx.frame_number(),
            &[super::SPILL_PRESSURE_LIMITS],
            EvictionCause::Spill,
            false,
        );
        assert_eq!(freed_before, 16 * MIB);
        assert!(bindless_mod.is_evicted_placeholder());
        assert!(!bindless_mod.is_disposed());
        assert!(bindless_mod.has_live_pool_owner_in_family());
        assert_eq!(bindless_clean.invalidated_sequence(), 0);

        // At `SPILL_READ_BACK_IDLE_FRAMES` (45), `cold_pooled_rt` drains cleanly,
        // while `direct_bindless_pinned` slots stay live in their pool.
        h.ctx.advance_frame();
        newer_at_2000.touch_used_frame(h.ctx.frame_number());
        let freed_at_45 = h.cache.trim_cold_textures(
            u64::MAX,
            h.ctx.frame_number(),
            &[super::SPILL_PRESSURE_LIMITS],
            EvictionCause::Spill,
            false,
        );
        assert_eq!(freed_at_45, 8 * MIB);
        assert!(
            cold_pooled_rt.invalidated_sequence() > 0,
            "cold non-pinned pooled RT must drain under Spill once idle >= 45 frames"
        );
        assert_eq!(bindless_clean.invalidated_sequence(), 0);
        assert!(!bindless_clean.is_disposed());
        assert!(!bindless_mod.is_disposed());
        assert!(bindless_clean.has_live_pool_owner_in_family());
        assert!(bindless_mod.has_live_pool_owner_in_family());

        // Even 10,000 frames later, `EvictionCause::Spill` never disposes or
        // removes `direct_bindless_pinned` textures from their pools.
        newer_at_2000.touch_used_frame(10_000);
        cold_pooled_rt.touch_used_frame(10_000);
        let freed_far_future = h.cache.trim_cold_textures(
            u64::MAX,
            10_000,
            &[super::SPILL_PRESSURE_LIMITS],
            EvictionCause::Spill,
            false,
        );
        assert_eq!(freed_far_future, 0);
        assert_eq!(bindless_clean.invalidated_sequence(), 0);
        assert!(!bindless_clean.is_disposed());
        assert!(!bindless_mod.is_disposed());
        assert!(bindless_clean.has_live_pool_owner_in_family());
        assert!(bindless_mod.has_live_pool_owner_in_family());
    }

    struct SysramMockRenderer {
        inner: crate::gpu_context::tests::MockRenderer,
        used_mib: Arc<std::sync::atomic::AtomicU64>,
        budget_mib: Arc<std::sync::atomic::AtomicU64>,
        spill_bytes: Arc<std::sync::atomic::AtomicU64>,
    }

    impl SysramMockRenderer {
        fn new(used_mib: u64, budget_mib: u64, spill_bytes: u64) -> Self {
            use std::sync::atomic::AtomicU64;
            Self {
                inner: crate::gpu_context::tests::MockRenderer::new(),
                used_mib: Arc::new(AtomicU64::new(used_mib)),
                budget_mib: Arc::new(AtomicU64::new(budget_mib)),
                spill_bytes: Arc::new(AtomicU64::new(spill_bytes)),
            }
        }
    }

    impl ryujinx_graphics_gal::BackendRenderer for SysramMockRenderer {
        type Pipeline =
            <crate::gpu_context::tests::MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Pipeline;
        type Window =
            <crate::gpu_context::tests::MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Window;
        type Texture =
            <crate::gpu_context::tests::MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Texture;
        type Program =
            <crate::gpu_context::tests::MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Program;
        type Sampler =
            <crate::gpu_context::tests::MockRenderer as ryujinx_graphics_gal::BackendRenderer>::Sampler;
        type CounterEvent =
            <crate::gpu_context::tests::MockRenderer as ryujinx_graphics_gal::BackendRenderer>::CounterEvent;
        type ImageArray =
            <crate::gpu_context::tests::MockRenderer as ryujinx_graphics_gal::BackendRenderer>::ImageArray;
        type TextureArray =
            <crate::gpu_context::tests::MockRenderer as ryujinx_graphics_gal::BackendRenderer>::TextureArray;
        type InterruptAction =
            <crate::gpu_context::tests::MockRenderer as ryujinx_graphics_gal::BackendRenderer>::InterruptAction;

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
        fn create_sampler(&self, info: ryujinx_graphics_gal::SamplerCreateInfo) -> Self::Sampler {
            self.inner.create_sampler(info)
        }
        fn create_texture(&self, info: ryujinx_graphics_gal::TextureCreateInfo) -> Self::Texture {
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
        fn vram_usage_mib(&self) -> (u64, u64) {
            use std::sync::atomic::Ordering::Relaxed;
            (self.used_mib.load(Relaxed), self.budget_mib.load(Relaxed))
        }
        fn vram_spill_bytes(&self) -> u64 {
            self.spill_bytes.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    #[test]
    fn demote_cold_direct_bindless_moves_superseded_and_cold_rts_in_place_and_promotes_back() {
        use ryujinx_graphics_gal::Texture as GalTexture;
        const MIB: u64 = 1024 * 1024;

        let renderer = SysramMockRenderer::new(0, 0, 0);
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            renderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let make_rt = |cache: &mut TextureCache<SysramMockRenderer>,
                       address: u64,
                       fmt: FormatInfo,
                       scale_mode: TextureScaleMode| {
            let width = 1024;
            let height = 256;
            let size_bytes =
                u64::try_from(width * height * i32::from(fmt.bytes_per_pixel)).unwrap();
            let mut tex_info = info(width, height, 1, Target::Texture2D, fmt);
            tex_info.gpu_address = address;
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                tex_info,
                SizeInfo::new_linear(size_bytes as i32),
                MultiRange::single(address, size_bytes),
                scale_mode,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            cache.add_to_index(&tex);
            tex
        };

        // 1. Superseded scaled `db=1` RGBA16F RT with live pool owner (2 MiB at 1x -> 8 MiB at 2x).
        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let superseded_rt = make_rt(&mut cache, 0x00_0000, rgba16f, TextureScaleMode::Eligible);
        superseded_rt.set_scale(2.0);
        assert_eq!(superseded_rt.scale_factor(), 2.0);
        assert_eq!(superseded_rt.vram_accounting_size(), 8 * MIB);
        superseded_rt.with_host_texture(|h| h.unwrap().set_data(vec![0xAA; 64]));
        superseded_rt.signal_modified();
        superseded_rt.increment_pool_reference(0x8000, 1, 0x1000, std::sync::Weak::new());
        superseded_rt.inc_direct_bindless_ref();
        superseded_rt.touch_used_frame(0);
        cache.track_pooled(&superseded_rt);

        let newer_at_1000 = make_rt(&mut cache, 0x00_0000, rgba16f, TextureScaleMode::Undesired);
        newer_at_1000.signal_modified();
        cache.lift(&newer_at_1000);

        // 2. Cold live `db=1` D32Float RT (1 MiB) with sentinel pixel payload.
        let d32f = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);
        let cold_depth_rt = make_rt(&mut cache, 0x20_0000, d32f, TextureScaleMode::Undesired);
        let payload = vec![0x5A_u8; 128];
        cold_depth_rt.with_host_texture(|h| h.unwrap().set_data(payload.clone()));
        cold_depth_rt.signal_modified();
        cold_depth_rt.increment_pool_reference(0x8000, 2, 0x3000, std::sync::Weak::new());
        cold_depth_rt.inc_direct_bindless_ref();
        cold_depth_rt.touch_used_frame(0);
        cache.track_pooled(&cold_depth_rt);
        assert_eq!(cold_depth_rt.vram_accounting_size(), MIB);
        assert_eq!(cache.sampler_lru_bytes, 9 * MIB);

        // At frame 7 (< PLACEHOLDER_SUPERSEDED_IDLE_FRAMES = 8), neither qualifies.
        newer_at_1000.touch_used_frame(7);
        let freed_7 = cache.trim_cold_textures(
            u64::MAX,
            7,
            &[super::SPILL_PRESSURE_LIMITS],
            EvictionCause::Spill,
            false,
        );
        assert_eq!(freed_7, 0);
        assert!(!superseded_rt.is_evicted_placeholder());
        assert!(!superseded_rt.is_in_system_memory());
        assert!(!cold_depth_rt.is_in_system_memory());

        // At frame 8, ONLY `superseded_rt` stubs in-place to a 0-RAM 1x1x1
        // placeholder (zero-copy) while PRESERVING `scale_factor == 2.0` and
        // live pool ownership; `cold_depth_rt` waits until DEMOTE_RT_IDLE_SPILL (16).
        newer_at_1000.touch_used_frame(8);
        let freed_8 = cache.trim_cold_textures(
            u64::MAX,
            8,
            &[super::SPILL_PRESSURE_LIMITS],
            EvictionCause::Spill,
            false,
        );
        assert_eq!(freed_8, 8 * MIB);
        assert!(superseded_rt.is_evicted_placeholder());
        assert!(!superseded_rt.is_in_system_memory());
        assert!(!superseded_rt.is_gpu_modified());
        assert_eq!(superseded_rt.vram_accounting_size(), 0);
        assert!(!superseded_rt.is_disposed());
        assert!(superseded_rt.has_live_pool_owner_in_family());
        assert_eq!(superseded_rt.scale_factor(), 2.0);
        assert_eq!(superseded_rt.scale_mode(), TextureScaleMode::Scaled);
        assert_eq!(cache.sampler_lru_bytes, MIB);
        // Zero-copy check: dead data was NOT copied into the 1x1x1 placeholder.
        superseded_rt.with_host_texture(|h| assert_eq!(h.unwrap().get_data(), Vec::<u8>::new()));
        assert!(!cold_depth_rt.is_in_system_memory());

        // At frame 15 (< 16), `cold_depth_rt` still stays in VRAM.
        newer_at_1000.touch_used_frame(15);
        let freed_15 = cache.trim_cold_textures(
            u64::MAX,
            15,
            &[super::SPILL_PRESSURE_LIMITS],
            EvictionCause::Spill,
            false,
        );
        assert_eq!(freed_15, 0);
        assert!(!cold_depth_rt.is_in_system_memory());

        // At frame 16, `cold_depth_rt` demotes in-place to system memory WITH
        // GPU-to-GPU copy preserving its exact contents, without disposal or pool removal.
        newer_at_1000.touch_used_frame(16);
        let freed_16 = cache.trim_cold_textures(
            u64::MAX,
            16,
            &[super::SPILL_PRESSURE_LIMITS],
            EvictionCause::Spill,
            false,
        );
        assert_eq!(freed_16, MIB);
        assert!(cold_depth_rt.is_in_system_memory());
        assert_eq!(cold_depth_rt.vram_accounting_size(), 0);
        assert_eq!(cache.sampler_lru_bytes, 0);
        assert!(!cold_depth_rt.is_disposed());
        assert!(cold_depth_rt.has_live_pool_owner_in_family());
        cold_depth_rt.with_host_texture(|h| assert_eq!(h.unwrap().get_data(), payload));

        // Promoting back via `ensure_vram_resident(false)` restores DEVICE_LOCAL
        // VRAM residency and preserves contents; subsequent calls are lock-free no-ops.
        assert!(cold_depth_rt.ensure_vram_resident(false));
        assert!(!cold_depth_rt.is_in_system_memory());
        assert_eq!(cold_depth_rt.vram_accounting_size(), MIB);
        cold_depth_rt.with_host_texture(|h| assert_eq!(h.unwrap().get_data(), payload));
        assert!(!cold_depth_rt.ensure_vram_resident(false));

        // Reconciling `sampler_lru` restores `sampler_lru_bytes` after promotion.
        cache.purge_untracked_entries();
        assert_eq!(cache.sampler_lru_bytes, MIB);

        // Re-binding a placeholder-evicted scaled RT through `TextureManager`
        // promotes it back to full-res VRAM at its preserved 2.0x scale.
        let mut mgr = crate::image::texture_manager::TextureManager::<SysramMockRenderer>::new();
        assert!(superseded_rt.is_evicted_placeholder());
        let _ = mgr.set_render_target_color(0, Some(Arc::clone(&superseded_rt)), 2.0);
        assert!(!superseded_rt.is_evicted_placeholder());
        assert!(!superseded_rt.is_in_system_memory());
        assert_eq!(superseded_rt.scale_factor(), 2.0);
        assert_eq!(superseded_rt.vram_accounting_size(), 8 * MIB);

        // 3. Unowned superseded scaled texture (`!has_live_pool_owner_in_family()`)
        //    at `age >= 120` DOES downscale to 1.0x upon demotion.
        let orphan_superseded = make_rt(&mut cache, 0x40_0000, rgba16f, TextureScaleMode::Eligible);
        orphan_superseded.set_scale(2.0);
        orphan_superseded.signal_modified();
        orphan_superseded.inc_direct_bindless_ref();
        orphan_superseded.touch_used_frame(0);
        cache.track_pooled(&orphan_superseded);
        let newer_at_5000 = make_rt(&mut cache, 0x40_0000, rgba16f, TextureScaleMode::Undesired);
        newer_at_5000.signal_modified();
        newer_at_5000.touch_used_frame(120);
        cache.lift(&newer_at_5000);
        superseded_rt.touch_used_frame(120);
        cold_depth_rt.touch_used_frame(120);
        let (demoted_orphan, _) =
            cache.demote_cold_direct_bindless(u64::MAX, 120, EvictionCause::Headroom);
        assert_eq!(demoted_orphan, 8 * MIB);
        assert!(orphan_superseded.is_in_system_memory());
        assert_eq!(orphan_superseded.scale_factor(), 1.0);
        assert_eq!(orphan_superseded.scale_mode(), TextureScaleMode::Eligible);
    }

    #[test]
    fn proactive_frame_boundary_demote_drains_cold_rts_updates_sampler_lru_and_preserves_scale() {
        use std::sync::atomic::Ordering::Relaxed;
        const MIB: u64 = 1024 * 1024;

        let renderer = SysramMockRenderer::new(7_500, 10_200, 0);
        let used_mib = Arc::clone(&renderer.used_mib);
        let budget_mib = Arc::clone(&renderer.budget_mib);
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            renderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let make_pooled_scaled_rt =
            |cache: &mut TextureCache<SysramMockRenderer>, addr: u64, slot: i32| {
                let mut tex_info = info(1024, 256, 1, Target::Texture2D, rgba16f);
                tex_info.gpu_address = addr;
                let tex = Texture::new(
                    Arc::clone(&ctx),
                    Arc::clone(&pm),
                    tex_info,
                    SizeInfo::new_linear(1024 * 256 * 8),
                    MultiRange::single(addr, 0x1000),
                    TextureScaleMode::Eligible,
                );
                tex.create_default_host_texture();
                tex.set_scale(2.0);
                tex.initialize_group(false, false);
                tex.signal_modified();
                tex.increment_pool_reference(0x8000, slot, addr, std::sync::Weak::new());
                tex.inc_direct_bindless_ref();
                tex.touch_used_frame(0);
                cache.add_to_index(&tex);
                cache.track_pooled(&tex);
                tex
            };

        let rt1 = make_pooled_scaled_rt(&mut cache, 0x1000, 1);
        let rt2 = make_pooled_scaled_rt(&mut cache, 0x3000, 2);
        assert_eq!(cache.sampler_lru_bytes, 16 * MIB);

        // Advance to frame 89 (< DEMOTE_RT_IDLE_PROACTIVE = 90): nothing demotes yet
        // even above 84% VRAM on a non-spilling >= 10 GiB GPU.
        used_mib.store(8_700, Relaxed);
        for _ in 0..89 {
            ctx.advance_frame();
        }
        cache.proactive_frame_boundary_demote();
        assert!(!rt1.is_in_system_memory());
        assert!(!rt2.is_in_system_memory());

        // Advance to frame 90; first verify small GPUs (<= 4608 MiB) are skipped.
        ctx.advance_frame();
        assert_eq!(ctx.frame_number(), 90);
        budget_mib.store(4_096, Relaxed);
        used_mib.store(3_200, Relaxed);
        cache.proactive_frame_boundary_demote();
        assert!(!rt1.is_in_system_memory());

        // Verify <= 72% on a non-spilling >= 8 GiB GPU (7,344 MiB trigger) does NOT demote.
        budget_mib.store(10_200, Relaxed);
        used_mib.store(7_344, Relaxed);
        cache.proactive_frame_boundary_demote();
        assert!(!rt1.is_in_system_memory());

        // Above 72% (7,500 MiB > 7,344 MiB -> targeting 66% = 6,732 MiB):
        // demotes both cold RTs at age == 90, keeps 2.0x scale on live pooled RTs,
        // and updates `sampler_lru_bytes` down to 0.
        used_mib.store(7_500, Relaxed);
        cache.proactive_frame_boundary_demote();
        assert!(rt1.is_in_system_memory());
        assert!(rt2.is_in_system_memory());
        assert_eq!(rt1.scale_factor(), 2.0);
        assert_eq!(rt1.scale_mode(), TextureScaleMode::Scaled);
        assert_eq!(rt2.scale_factor(), 2.0);
        assert_eq!(rt2.scale_mode(), TextureScaleMode::Scaled);
        assert_eq!(cache.sampler_lru_bytes, 0);

        // Promoting rt1 back to VRAM and reconciling restores `sampler_lru_bytes`.
        assert!(rt1.ensure_vram_resident(false));
        cache.purge_untracked_entries();
        assert_eq!(cache.sampler_lru_bytes, 8 * MIB);
    }

    #[test]
    fn make_room_at_does_not_set_trim_exhausted_when_demote_hits_batch_cap() {
        use std::time::{Duration, Instant};
        const MIB: u64 = 1024 * 1024;

        // 9,600 / 10,200 MiB (94% > 78%) -> deficit is ~640+ MiB, exceeding the
        // 256 MiB mid-frame demotion cap.
        let renderer = SysramMockRenderer::new(9_600, 10_200, 0);
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            renderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let mut rts = Vec::new();
        for i in 0..4u64 {
            // 2048x2048 RGBA16F at 2.0x scale = 128 MiB each (4 * 128 = 512 MiB total).
            let addr = 0x1000 + i * 0x2000;
            let mut tex_info = info(2048, 2048, 1, Target::Texture2D, rgba16f);
            tex_info.gpu_address = addr;
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                tex_info,
                SizeInfo::new_linear(2048 * 2048 * 8),
                MultiRange::single(addr, 0x1000),
                TextureScaleMode::Eligible,
            );
            tex.create_default_host_texture();
            tex.set_scale(2.0);
            assert_eq!(tex.vram_accounting_size(), 128 * MIB);
            tex.initialize_group(false, false);
            tex.signal_modified();
            tex.increment_pool_reference(0x8000, i as i32, addr, std::sync::Weak::new());
            tex.inc_direct_bindless_ref();
            tex.touch_used_frame(0);
            cache.add_to_index(&tex);
            cache.track_pooled(&tex);
            rts.push(tex);
        }

        for _ in 0..60 {
            ctx.advance_frame();
        }
        let t0 = Instant::now();
        cache.evict_for_vram_pressure_at(t0);
        let demoted_first = rts.iter().filter(|t| t.is_in_system_memory()).count();
        assert_eq!(
            demoted_first, 2,
            "mid-frame pass must stop at the 256 MiB batch cap (2 x 128 MiB)"
        );
        assert!(
            cache.trim_exhausted.is_none(),
            "hitting the per-trim demotion batch cap must NOT trigger the 15-frame trim_exhausted blackout"
        );

        // Once the remaining 2 RTs are demoted on the next trim (after settle window),
        // there are no eligible candidates left; now `trim_exhausted` IS set cleanly.
        let t1 = t0 + Duration::from_secs(2);
        cache.evict_for_vram_pressure_at(t1);
        assert_eq!(rts.iter().filter(|t| t.is_in_system_memory()).count(), 4);
        assert!(
            cache.trim_exhausted.is_some(),
            "genuinely exhausting all candidates with freed < wanted must set trim_exhausted"
        );
    }

    #[test]
    fn track_sampled_texture_demotes_cold_direct_bindless_above_65_pct() {
        const MIB: u64 = 1024 * 1024;

        // 4,200 / 6,144 MiB = 68.4% on a 6 GiB (< 7_000 MiB) card keeps the
        // protective 65% trigger (< 85% destructive trigger).
        let renderer = SysramMockRenderer::new(4_200, 6_144, 0);
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            renderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        cache.sampler_budget_bytes = 2 * MIB;

        let d32f = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);
        let mut rt_info = info(1024, 1024, 1, Target::Texture2D, d32f);
        rt_info.gpu_address = 0x1000;
        let cold_db_rt = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            rt_info,
            SizeInfo::new_linear(1024 * 1024 * 4),
            MultiRange::single(0x1000, 0x1000),
            TextureScaleMode::Undesired,
        );
        cold_db_rt.create_default_host_texture();
        cold_db_rt.initialize_group(false, false);
        cold_db_rt.increment_pool_reference(0x8000, 1, 0x1000, std::sync::Weak::new());
        cold_db_rt.inc_direct_bindless_ref();
        cold_db_rt.touch_used_frame(0);
        cache.add_to_index(&cold_db_rt);
        cache.track_pooled(&cold_db_rt);
        assert_eq!(cache.sampler_lru_bytes, 4 * MIB);

        for _ in 0..90 {
            ctx.advance_frame();
        }
        let mut new_info = info(256, 256, 1, Target::Texture2D, d32f);
        new_info.gpu_address = 0x5000;
        let new_tex = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            new_info,
            SizeInfo::new_linear(256 * 256 * 4),
            MultiRange::single(0x5000, 0x1000),
            TextureScaleMode::Undesired,
        );
        new_tex.create_default_host_texture();
        cache.track_sampled_texture(&new_tex);

        assert!(
            cold_db_rt.is_in_system_memory(),
            "cold db=1 RT in over-budget sampler_lru must demote when VRAM > 65% on < 10 GiB card"
        );
        assert!(
            cache.sampler_lru_bytes < 4 * MIB,
            "sampler_lru_bytes must drop after in-place demotion"
        );
    }

    #[test]
    fn sysram_demotion_headroom_protects_tight_host_ram_from_oom() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        // Unknown / mock host RAM imposes no cap and allows proactive demotion.
        assert_eq!(
            super::sysram_demotion_headroom_bytes(0, 0, 9_000, 0),
            u64::MAX
        );
        assert!(super::allow_proactive_sysram_demotion_for(0, 11_264));

        // 12 GiB host (e.g. 11.6 GiB RAM + 11 GiB VRAM 1080 Ti box):
        // proactive demotion is disabled, and real OS MemAvailable <= 3 GiB
        // blocks even emergency demotion (0 headroom).
        assert!(!super::allow_proactive_sysram_demotion_for(
            12 * GIB,
            11_264
        ));
        // .118 (16 GiB RAM + 4 GiB GTX 1650): still allows Layer-2 SysRAM demotion.
        assert!(super::allow_proactive_sysram_demotion_for(16 * GIB, 4096));
        // .248 (15.5–16 GiB RAM + 11 GiB GTX 1080 Ti): VRAM >= 60% of host RAM -> disabled.
        assert!(!super::allow_proactive_sysram_demotion_for(
            16 * GIB,
            11_264
        ));
        assert!(!super::allow_proactive_sysram_demotion_for(
            15_500 * MIB,
            11_264
        ));
        assert!(super::allow_proactive_sysram_demotion_for(32 * GIB, 11_264));
        assert_eq!(
            super::sysram_demotion_headroom_bytes(12 * GIB, 2_800 * MIB, 6_000, 0),
            0
        );
        assert_eq!(
            super::sysram_demotion_headroom_bytes(12 * GIB, 5 * GIB, 6_000, 0),
            GIB
        );
        assert_eq!(
            super::sysram_demotion_headroom_bytes(12 * GIB, 0, 6_000, 0),
            1_536 * MIB
        );
        assert_eq!(
            super::sysram_demotion_headroom_bytes(12 * GIB, 0, 8_700, 0),
            (9 * 1024 - 8_700) * MIB
        );
        assert_eq!(
            super::sysram_demotion_headroom_bytes(12 * GIB, 0, 9_500, 0),
            0
        );
        assert_eq!(
            super::sysram_demotion_headroom_bytes(12 * GIB, 0, 5_000, 1_536 * MIB),
            0
        );

        // <= 18 GiB (including 16 GiB hosts) caps live demoted sysram at 1.5 GiB;
        // 20 GiB caps at 2.5 GiB; 32 GiB caps at 8 GiB.
        assert_eq!(
            super::sysram_demotion_headroom_bytes(16 * GIB, 12 * GIB, 6_000, 0),
            1_536 * MIB
        );
        assert_eq!(
            super::sysram_demotion_headroom_bytes(20 * GIB, 15 * GIB, 6_000, 0),
            2_560 * MIB
        );
        assert_eq!(
            super::sysram_demotion_headroom_bytes(32 * GIB, 26 * GIB, 8_000, 0),
            8 * GIB
        );
    }

    #[test]
    fn placeholder_eviction_bypasses_tight_host_ram_on_1080ti_and_sampler_budget() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        // GTX 1080 Ti host: 11 GiB VRAM (`11_264 MiB`) + 15.5 GiB host RAM ->
        // `allow_proactive_sysram_demotion_for` is FALSE, so 0 bytes of host RAM
        // may be used for demotion. Use 9,600 / 11,264 MiB (85.2% > 84% non-spilling trigger).
        let renderer = SysramMockRenderer::new(9_600, 11_264, 0);
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            renderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        cache.host_ram_bytes = 15_500 * MIB;
        cache.sampler_budget_bytes = 4 * MIB;
        assert!(!super::allow_proactive_sysram_demotion_for(
            cache.host_ram_bytes,
            11_264
        ));

        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let d32f = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);

        let make_db_rt = |cache: &mut TextureCache<SysramMockRenderer>,
                          addr: u64,
                          slot: i32,
                          fmt: FormatInfo,
                          w: i32,
                          h: i32| {
            let sz = u64::try_from(w * h * i32::from(fmt.bytes_per_pixel)).unwrap();
            let mut tex_info = info(w, h, 1, Target::Texture2D, fmt);
            tex_info.gpu_address = addr;
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                tex_info,
                SizeInfo::new_linear(sz as i32),
                MultiRange::single(addr, sz),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            tex.increment_pool_reference(0x8000, slot, addr, std::sync::Weak::new());
            tex.inc_direct_bindless_ref();
            tex.touch_used_frame(0);
            cache.add_to_index(&tex);
            cache.track_pooled(&tex);
            tex
        };

        // Tier 0: superseded `db=1` RT (2 MiB) overwritten by a newer RT.
        let sup_rt = make_db_rt(&mut cache, 0x00_0000, 1, rgba16f, 512, 512);
        sup_rt.signal_modified();
        let newer = make_db_rt(&mut cache, 0x00_0000, 2, rgba16f, 512, 512);
        newer.signal_modified();

        // Tier 1: cold non-superseded `db=1` D32Float RT (1 MiB) and another (1 MiB).
        let cold_rt_a = make_db_rt(&mut cache, 0x20_0000, 3, d32f, 512, 512);
        cold_rt_a.signal_modified();
        let cold_rt_b = make_db_rt(&mut cache, 0x40_0000, 4, d32f, 512, 512);
        cold_rt_b.mark_sampler_owned();

        // At frame 8, `proactive_frame_boundary_demote()` stubs Tier 0 (`sup_rt`)
        // to a 0-RAM placeholder even though `allow_proactive_sysram_demotion_for`
        // is FALSE! `cold_rt_a` and `cold_rt_b` wait until age 30.
        for _ in 0..8 {
            ctx.advance_frame();
        }
        newer.touch_used_frame(8);
        cache.proactive_frame_boundary_demote();
        assert!(sup_rt.is_evicted_placeholder());
        assert!(!sup_rt.is_in_system_memory());
        assert!(!sup_rt.is_disposed());
        assert!(sup_rt.has_live_pool_owner_in_family());
        assert_eq!(sup_rt.vram_accounting_size(), 0);
        assert!(!cold_rt_a.is_evicted_placeholder());
        assert!(!cold_rt_b.is_evicted_placeholder());

        // At frame 90 (`DEMOTE_RT_IDLE_PROACTIVE` for non-spilling discrete GPUs),
        // `track_sampled_texture()` over `sampler_budget` (> 84% VRAM) stubs Tier-1
        // cold RTs (`cold_rt_a`, `cold_rt_b`) to 0-RAM placeholders unconditionally
        // (NOT gated on `allow_proactive_sysram_demotion_for`).
        for _ in 8..90 {
            ctx.advance_frame();
        }
        newer.touch_used_frame(90);
        let mut trigger_info = info(512, 512, 1, Target::Texture2D, rgba16f);
        trigger_info.gpu_address = 0x60_0000;
        let trigger_tex = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            trigger_info,
            SizeInfo::new_linear(2 * MIB as i32),
            MultiRange::single(0x60_0000, 2 * MIB),
            TextureScaleMode::Undesired,
        );
        trigger_tex.create_default_host_texture();
        // Mid-frame `track_sampled_texture()` stubs clean non-GPU-modified
        // `cold_rt_b` immediately while deferring GPU-modified `cold_rt_a`
        // (which would require a GPU readback flush) to `proactive_frame_boundary_demote()`.
        cache.track_sampled_texture(&trigger_tex);
        assert!(!cold_rt_a.is_evicted_placeholder());
        assert!(cold_rt_b.is_evicted_placeholder());
        assert!(!cold_rt_b.is_in_system_memory());
        assert_eq!(cold_rt_b.vram_accounting_size(), 0);

        // At frame boundary (`present()`), `proactive_frame_boundary_demote()`
        // flushes and stubs GPU-modified `cold_rt_a` cleanly.
        cache.proactive_frame_boundary_demote();
        assert!(cold_rt_a.is_evicted_placeholder());
        assert!(!cold_rt_a.is_in_system_memory());
        assert_eq!(cold_rt_a.vram_accounting_size(), 0);

        // Verify 8-12 GiB Balanced soft budgets scale proportionally (`44%` capped at 4608 MiB
        // for sampler budget, `35%` capped at 3840 MiB for AutoDeleteCache).
        use crate::graphics_config::VramUsageMode::Balanced;
        let s_8g = TextureCache::<MockRenderer>::sampler_budget_for_mode(Balanced, 8 * GIB);
        let s_11g = TextureCache::<MockRenderer>::sampler_budget_for_mode(Balanced, 11 * GIB);
        let s_12g = TextureCache::<MockRenderer>::sampler_budget_for_mode(Balanced, 12 * GIB);
        assert_eq!(s_8g, (8 * GIB / 100) * 44);
        assert_eq!(s_11g, 4608 * MIB);
        assert_eq!(s_12g, 4608 * MIB);
        let mut adc = crate::image::auto_delete_cache::AutoDeleteCache::<MockRenderer>::new();
        adc.initialize_with_mode(11 * GIB, 16 * GIB, Balanced);
        assert_eq!(adc.max_cache_memory_usage(), 3840 * MIB);
    }

    /// Textures at `0x10_0000` that share guest memory.
    struct AliasFixture {
        cache: TextureCache<SysramMockRenderer>,
        ctx: Arc<crate::gpu_context::GpuContext<SysramMockRenderer>>,
        pm: Arc<crate::memory::PhysicalMemory>,
    }

    impl AliasFixture {
        const ADDRESS: u64 = 0x10_0000;
        const SIZE: u64 = 0x8_0000;

        fn new() -> Self {
            let ctx = Arc::new(crate::gpu_context::GpuContext::new(
                SysramMockRenderer::new(8_000, 11_264, 0),
                crate::graphics_config::GraphicsConfig::default(),
                ryujinx_common::configuration::DirtyHacks::default(),
            ));
            ctx.set_gpu_thread();
            let pm = Arc::new(make_test_physical_memory(0x80_0000));
            let cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
            Self { cache, ctx, pm }
        }

        fn linear_info(address: u64, height: i32, format: FormatInfo) -> TextureInfo {
            TextureInfo {
                gpu_address: address,
                is_linear: true,
                stride: 512 * i32::from(format.bytes_per_pixel),
                ..info(512, height, 1, Target::Texture2D, format)
            }
        }

        /// A render target that the GPU filled with `value`, while guest memory is zeroed.
        fn render_target(&self, value: u8) -> Arc<Texture<SysramMockRenderer>> {
            let format = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
            let tex_info = Self::linear_info(Self::ADDRESS, 128, format);
            let tex = Texture::new(
                Arc::clone(&self.ctx),
                Arc::clone(&self.pm),
                tex_info,
                tex_info.calculate_size_info(0),
                MultiRange::single(Self::ADDRESS, Self::SIZE),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            tex.synchronize_memory();
            tex.with_host_texture(|host| {
                let data = vec![value; Self::SIZE as usize];
                ryujinx_graphics_gal::Texture::set_data(host.unwrap(), data);
            });
            tex.signal_modified();
            tex.touch_used_frame(self.ctx.frame_number());
            tex
        }

        /// Create a texture that no copies can be made to, at the second half of the others.
        fn overwrite_second_half(&mut self) -> Arc<Texture<SysramMockRenderer>> {
            self.create_over(
                MultiRange::single(Self::ADDRESS + Self::SIZE / 2, Self::SIZE / 2),
                crate::image::TextureSearchFlags::DISCARD_DATA,
            )
        }

        /// Create a texture that no copies can be made to, and that covers the others.
        fn create_over_all(
            &mut self,
            flags: crate::image::TextureSearchFlags,
        ) -> Arc<Texture<SysramMockRenderer>> {
            self.create_over(MultiRange::single(Self::ADDRESS, Self::SIZE), flags)
        }

        fn create_over(
            &mut self,
            range: MultiRange,
            flags: crate::image::TextureSearchFlags,
        ) -> Arc<Texture<SysramMockRenderer>> {
            let format = FormatInfo::new(Format::R8Unorm, 1, 1, 1, 1);
            let address = range.base_address();
            let height = i32::try_from(range.total_size() / 512).unwrap();
            let tex_info = Self::linear_info(address, height, format);
            self.cache
                .find_or_create_texture(address, tex_info, flags, Some(range), 0)
                .expect("a new texture")
        }

        /// A render target like [`Self::render_target`] that only a texture pool keeps.
        fn pooled_render_target(&mut self, value: u8) -> Arc<Texture<SysramMockRenderer>> {
            let tex = self.render_target(value);
            self.cache.add_to_index(&tex);
            tex.increment_pool_reference(0x9000, 0, Self::ADDRESS, std::sync::Weak::new());
            tex.inc_direct_bindless_ref();
            tex
        }

        /// As if shaders sampled from a direct bindless array with `textures` in it.
        fn bind_array(&mut self, textures: &[Arc<Texture<SysramMockRenderer>>]) {
            let slots: Vec<_> = (0..)
                .zip(textures)
                .map(|(slot, tex)| (slot, Arc::clone(tex), 0))
                .collect();
            self.cache.use_direct_array(&slots);
        }

        /// What a trim ahead of an emergency makes a placeholder of.
        fn trim_to_placeholder(&self, texture: &Arc<Texture<SysramMockRenderer>>) -> u64 {
            self.cache
                .evict_cold_direct_bindless_to_placeholder_with_caps(
                    u64::MAX,
                    self.ctx.frame_number(),
                    EvictionCause::Headroom,
                    11_264,
                    0,
                    u64::MAX,
                    usize::MAX,
                    true,
                    true,
                    std::slice::from_ref(texture),
                )
                .0
        }

        fn advance_frames(&self, count: u64) {
            for _ in 0..count {
                self.ctx.advance_frame();
            }
        }

        fn evict(&mut self, texture: &Arc<Texture<SysramMockRenderer>>) {
            let frame = self.ctx.frame_number();
            self.cache
                .evict_selected(&[Arc::clone(texture)], frame, EvictionCause::Headroom);
            crate::image::texture::drain_retired_eviction_buffers(&self.ctx);
        }

        /// Bytes that each half of guest memory consists of.
        fn guest_halves(&self) -> [u8; 2] {
            [0, 1].map(|half| {
                let address = Self::ADDRESS + half * Self::SIZE / 2;
                let bytes = self.pm.get_span(address, (Self::SIZE / 2) as usize, false);
                assert!(bytes.iter().all(|&byte| byte == bytes[0]), "half {half}");
                bytes[0]
            })
        }

        fn write_second_half(&self, value: u8) {
            let address = Self::ADDRESS + Self::SIZE / 2;
            self.pm
                .write_untracked(address, &vec![value; (Self::SIZE / 2) as usize]);
        }
    }

    #[test]
    fn half_superseded_rts_write_back_the_other_half_when_evicted() {
        for uses_placeholder in [false, true] {
            let mut fx = AliasFixture::new();
            let old = fx.render_target(0xAB);
            fx.cache.add_to_index(&old);
            old.inc_direct_bindless_ref();
            fx.advance_frames(10);
            let newer = fx.overwrite_second_half();
            newer.signal_modified();
            assert!(old.is_gpu_modified());
            assert!(!old.is_marked_superseded());
            assert_eq!(fx.cache.superseded_state(&old), Superseded::Mostly);

            // As if the newer one was written back first.
            fx.write_second_half(0xCD);
            if uses_placeholder {
                let evict = |allow_flush| {
                    fx.cache
                        .evict_cold_direct_bindless_to_placeholder_with_caps(
                            u64::MAX,
                            fx.ctx.frame_number(),
                            EvictionCause::Headroom,
                            11_264,
                            0,
                            u64::MAX,
                            usize::MAX,
                            false,
                            allow_flush,
                            std::slice::from_ref(&old),
                        )
                };
                // Reading it back has to wait for the end of the frame.
                assert_eq!(evict(false), (0, false));
                assert!(!old.is_evicted_placeholder());
                assert_eq!(evict(true), (AliasFixture::SIZE, false));
                assert!(old.is_evicted_placeholder());
            } else {
                fx.evict(&old);
            }
            assert!(!old.is_gpu_modified());
            assert_eq!(fx.guest_halves(), [0xAB, 0xCD]);
        }
    }

    #[test]
    fn creating_a_texture_over_half_of_an_rt_keeps_the_other_half() {
        // Recently used ones stay in the cache, older ones leave it.
        for (age, stays) in [(10, true), (40, false)] {
            let mut fx = AliasFixture::new();
            let old = fx.render_target(0xAB);
            fx.cache.add_to_index(&old);
            fx.cache.lift(&old);
            old.increment_reference_count();
            fx.advance_frames(age);
            fx.write_second_half(0xCD);
            let _newer = fx.overwrite_second_half();

            assert!(!old.is_marked_superseded());
            assert_eq!(old.cache_node().is_some(), stays);
            assert_eq!(old.is_gpu_modified(), stays);
            if stays {
                assert_eq!(fx.guest_halves(), [0, 0xCD]);
                fx.evict(&old);
            }
            crate::image::texture::drain_retired_eviction_buffers(&fx.ctx);
            assert_eq!(fx.guest_halves(), [0xAB, 0xCD]);
        }
    }

    #[test]
    fn find_present_texture_restores_placeholders() {
        let mut fx = AliasFixture::new();
        let output = fx.render_target(0xAB);
        fx.cache.add_to_index(&output);
        assert!(output.evict_to_placeholder(false) > 0);

        let found = fx
            .cache
            .find_present_texture(AliasFixture::ADDRESS, &output.info())
            .expect("the render target");
        assert!(Arc::ptr_eq(&found, &output));
        assert!(!found.is_evicted_placeholder());
        found.with_host_texture(|host| {
            let host = host.unwrap();
            assert_eq!(ryujinx_graphics_gal::Texture::width(host), 512);
            let data = ryujinx_graphics_gal::Texture::get_data(host);
            assert_eq!(data.len(), AliasFixture::SIZE as usize);
            assert!(data.iter().all(|&byte| byte == 0xAB));
        });
    }

    #[test]
    fn broadened_rt_supersession_detects_25pct_1mib_and_50pct_collective_overlaps() {
        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * KIB;

        let mut h = PressureHarness::new(8_000, 11_264, 0);
        let d32 = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);
        let rgba8 = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);

        let make_range_tex = |h: &mut PressureHarness,
                              addr: u64,
                              size: u64,
                              fmt: FormatInfo,
                              sampler_owned: bool| {
            let mut tex_info = info(512, 512, 1, Target::Texture2D, fmt);
            tex_info.gpu_address = addr;
            let tex = Texture::new(
                Arc::clone(&h.ctx),
                Arc::clone(&h.pm),
                tex_info,
                SizeInfo::new_linear(size as i32),
                MultiRange::single(addr, size),
                TextureScaleMode::Undesired,
            );
            if sampler_owned {
                tex.mark_sampler_owned();
            }
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            h.cache.add_to_index(&tex);
            tex
        };

        // 1. 8 MiB D32Float RT at [0x00_0000 .. 0x80_0000):
        //    - A 512 KiB or flat 1 MiB (12.5%) newer RT does NOT supersede a multi-MiB RT.
        //    - A 4 MiB (>= 50%) newer RT DOES supersede it.
        let rt_8m = make_range_tex(&mut h, 0x00_0000, 8 * MIB, d32, true);
        rt_8m.signal_modified();
        rt_8m.touch_used_frame(0);

        let small_ov = make_range_tex(&mut h, 0x00_0000, 512 * KIB, d32, false);
        small_ov.signal_modified();
        small_ov.touch_used_frame(1);
        assert_eq!(h.cache.superseded_state(&rt_8m), Superseded::No);

        let one_mib_ov = make_range_tex(&mut h, 0x10_0000, MIB, d32, false);
        one_mib_ov.signal_modified();
        one_mib_ov.touch_used_frame(2);
        assert!(
            h.cache.superseded_state(&rt_8m) == Superseded::No,
            "flat 1 MiB overlap (12.5%) must not supersede an 8 MiB RT"
        );

        let four_mib_ov = make_range_tex(&mut h, 0x20_0000, 4 * MIB, d32, false);
        four_mib_ov.signal_modified();
        four_mib_ov.touch_used_frame(3);
        assert_eq!(h.cache.superseded_state(&rt_8m), Superseded::Mostly);

        //    - Together with those for the rest of it, it can be dropped.
        for (addr, size) in [(0x08_0000, 512 * KIB), (0x60_0000, 2 * MIB)] {
            let rest_ov = make_range_tex(&mut h, addr, size, d32, false);
            rest_ov.signal_modified();
            rest_ov.touch_used_frame(4);
        }
        assert_eq!(h.cache.superseded_state(&rt_8m), Superseded::Fully);

        // 2. 2 MiB non-sampler RGBA8 RT at [0x100_0000 .. 0x120_0000):
        //    - Two 400 KiB newer RTs overlapping the SAME [0x100_0000 .. 0x106_4000)
        //      subrange cover only 400 KiB (< 25% = 512 KiB and union < 50% = 1 MiB) -> NOT superseded.
        //    - Adding two more distinct 400 KiB newer RTs raises merged union to
        //      1,200 KiB (>= 50% = 1,024 KiB) -> superseded!
        let rt_2m = make_range_tex(&mut h, 0x100_0000, 2 * MIB, rgba8, false);
        rt_2m.signal_modified();
        rt_2m.touch_used_frame(0);

        let dup_a = make_range_tex(&mut h, 0x100_0000, 400 * KIB, rgba8, false);
        dup_a.signal_modified();
        dup_a.touch_used_frame(1);
        let dup_b = make_range_tex(&mut h, 0x100_0000, 400 * KIB, rgba8, false);
        dup_b.signal_modified();
        dup_b.touch_used_frame(2);
        assert!(
            h.cache.superseded_state(&rt_2m) == Superseded::No,
            "overlapping duplicate intervals must be merged rather than double-counted"
        );

        let seg_2 = make_range_tex(&mut h, 0x100_0000 + 400 * KIB, 400 * KIB, rgba8, false);
        seg_2.signal_modified();
        seg_2.touch_used_frame(3);
        let seg_3 = make_range_tex(&mut h, 0x100_0000 + 800 * KIB, 400 * KIB, rgba8, false);
        seg_3.signal_modified();
        seg_3.touch_used_frame(4);
        assert!(
            h.cache.superseded_state(&rt_2m) == Superseded::Mostly,
            "multiple newer RTs covering >= 50% merged range must mostly supersede"
        );

        // 3. A sampled non-float RGBA8 texture (`is_sampler_owned() == true`) still
        //    requires 100% containment (50% partial overlap does NOT supersede it).
        let sampled_2m = make_range_tex(&mut h, 0x200_0000, 2 * MIB, rgba8, true);
        sampled_2m.signal_modified();
        sampled_2m.touch_used_frame(0);
        let half_ov = make_range_tex(&mut h, 0x200_0000, MIB, rgba8, false);
        half_ov.signal_modified();
        half_ov.touch_used_frame(1);
        assert_eq!(h.cache.superseded_state(&sampled_2m), Superseded::No);
    }

    #[test]
    fn non_cached_incompatible_overlap_marks_superseded_and_stubs_beyond_alias_cap() {
        use crate::image::TextureSearchFlags;
        const MIB: u64 = 1024 * 1024;
        // > 88% VRAM pressure lowers `max_transient_aliases` from 32 to 16 on >= 8 GiB GPUs
        // (10,100 / 11,264 = 89.7% > 88%).
        let renderer = SysramMockRenderer::new(10_100, 11_264, 0);
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            renderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let d32f = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);

        // Create 18 pooled/orphan (`cache_node().is_none()`) `db=1` RTs at 0x1000
        // with distinct incompatible formats/dimensions (exceeding cap = 16 at > 75% VRAM).
        let mut orphan_rts = Vec::new();
        for i in 0..18i32 {
            let fmt = if i % 2 == 0 { rgba16f } else { d32f };
            let w = 256 + i * 32;
            let h = 256;
            let sz = u64::try_from(w * h * i32::from(fmt.bytes_per_pixel)).unwrap();
            let mut tex_info = info(w, h, 1, Target::Texture2D, fmt);
            tex_info.gpu_address = 0x1000;
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                tex_info,
                SizeInfo::new_linear(sz as i32),
                MultiRange::single(0x1000, sz),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            tex.signal_modified();
            tex.increment_pool_reference(0x9000, i, 0x1000, std::sync::Weak::new());
            tex.inc_direct_bindless_ref();
            tex.touch_used_frame(0);
            cache.add_to_index(&tex);
            orphan_rts.push(tex);
        }

        // Advance 10 frames (>= PLACEHOLDER_SUPERSEDED_IDLE_FRAMES = 8) and create
        // a new incompatible RT overlapping 0x1000.
        for _ in 0..10 {
            ctx.advance_frame();
        }
        // One of them is in a direct array that is still bound.
        let in_bound_array = orphan_rts.pop().unwrap();
        cache.use_direct_array(&[(17, Arc::clone(&in_bound_array), 0)]);
        let mut new_info = info(1024, 512, 1, Target::Texture2D, d32f);
        new_info.gpu_address = 0x1000;
        let _new_rt = cache
            .find_or_create_texture(
                0x1000,
                new_info,
                TextureSearchFlags::DISCARD_DATA,
                Some(MultiRange::single(0x1000, 2 * MIB)),
                0,
            )
            .expect("create new overlapping RT");

        for rt in &orphan_rts {
            assert!(
                rt.is_marked_superseded(),
                "non-cached incompatible overlap must be marked superseded"
            );
            assert!(
                !rt.is_gpu_modified(),
                "superseded overlap must discard stale gpu_modified state"
            );
            assert!(
                rt.is_evicted_placeholder(),
                "idle db=1 overlap past transient alias cap (16 at >88% VRAM) must stub to 1x1x1 placeholder"
            );
            assert!(!rt.is_disposed());
        }
        assert!(in_bound_array.is_marked_superseded());
        assert!(!in_bound_array.is_gpu_modified());
        assert!(
            in_bound_array.is_evicted_placeholder(),
            "there is nothing left that shaders could sample through the array"
        );

        // Reusing one of the stubbed RTs clears `superseded` and restores full-res VRAM.
        let reused = cache
            .find_or_create_texture(
                0x1000,
                orphan_rts[0].info(),
                TextureSearchFlags::DISCARD_DATA,
                Some(orphan_rts[0].range()),
                0,
            )
            .expect("find existing RT");
        assert!(Arc::ptr_eq(&reused, &orphan_rts[0]));
        assert!(!reused.is_marked_superseded());
        assert!(!reused.is_evicted_placeholder());
    }

    #[test]
    fn textures_of_bound_direct_arrays_only_become_placeholders_under_severe_or_spill_pressure() {
        for (budget, cause, is_emergency) in [
            (11_264, EvictionCause::Headroom, false),
            (11_264, EvictionCause::Severe, true),
            (11_264, EvictionCause::Spill, true),
            (4_096, EvictionCause::Headroom, false),
            (4_096, EvictionCause::Severe, true),
            (4_096, EvictionCause::Spill, true),
        ] {
            let mut h = PressureHarness::new(budget, budget, 0);
            // One that newer textures replaced, and a render target.
            let textures = [(0x1000, 8), (0x3000, 4)].map(|(address, size_mib)| {
                let tex = h.make_rgba8(address, size_mib);
                tex.reprotect_without_upload();
                tex.inc_direct_bindless_ref();
                tex.touch_used_frame(0);
                tex
            });
            textures[0].mark_superseded();
            let slots = [0, 1].map(|slot| (slot, Arc::clone(&textures[slot as usize]), 0));
            let evict = |h: &PressureHarness| {
                let (freed, _) = h.cache.evict_cold_direct_bindless_to_placeholder_with_caps(
                    u64::MAX,
                    h.ctx.frame_number(),
                    cause,
                    budget,
                    0,
                    u64::MAX,
                    usize::MAX,
                    true,
                    true,
                    &textures,
                );
                freed / (1024 * 1024)
            };

            for _ in 0..200 {
                h.ctx.advance_frame();
            }
            h.cache.use_direct_array(&slots);
            for _ in 1..super::PLACEHOLDER_SUPERSEDED_IDLE_FRAMES {
                h.ctx.advance_frame();
            }
            // Shaders can expect nothing from the superseded one.
            let expected = if is_emergency { 12 } else { 8 };
            assert_eq!(evict(&h), expected, "{cause:?} with {budget} MiB");
            if is_emergency {
                continue;
            }

            // The other is as cold as any once the array is no longer bound.
            h.ctx.advance_frame();
            assert_eq!(evict(&h), 0, "{cause:?} with {budget} MiB");
            for _ in 0..super::DEMOTE_RT_IDLE_PROACTIVE {
                h.ctx.advance_frame();
            }
            assert_eq!(evict(&h), 4, "{cause:?} with {budget} MiB");
        }
    }

    #[test]
    fn textures_of_bound_direct_arrays_move_to_system_memory_under_headroom_pressure() {
        let mut fx = AliasFixture::new();
        let tex = fx.render_target(0xAB);
        fx.cache.add_to_index(&tex);
        tex.inc_direct_bindless_ref();
        fx.advance_frames(super::DEMOTE_RT_IDLE_PROACTIVE);
        fx.cache.use_direct_array(&[(0, Arc::clone(&tex), 0)]);

        let demote = |cause| {
            fx.cache.demote_cold_direct_bindless_with_caps(
                u64::MAX,
                fx.ctx.frame_number(),
                cause,
                11_264,
                0,
                u64::MAX,
                usize::MAX,
                std::slice::from_ref(&tex),
            )
        };
        // Shaders still sample the exact real pixels from system memory, so proactive
        // `Headroom` demotion migrates cold bindless RTs before VRAM spills.
        assert_eq!(demote(EvictionCause::Headroom), (AliasFixture::SIZE, false));
        assert!(tex.is_in_system_memory());
        assert!(!tex.is_evicted_placeholder());
    }

    #[test]
    fn routine_trims_keep_all_textures_of_bound_direct_arrays() {
        use std::time::{Duration, Instant};

        // 80%, where trims make room although it is no emergency.
        let mut h = PressureHarness::new(9_000, 11_264, 0);
        let pooled_rt = h.make_rgba8(0x1000, 8);
        pooled_rt.reprotect_without_upload();
        pooled_rt.signal_modified();
        pooled_rt.touch_used_frame(0);
        h.cache.track_pooled(&pooled_rt);
        let textures = [
            pooled_rt,
            h.insert_pooled(0x3000, 8),
            h.insert_cold_rt(0x5000, 8, 0),
        ];
        for (slot, tex) in (0..).zip(&textures) {
            let address = tex.range().base_address();
            tex.increment_pool_reference(0x9000, slot, address, std::sync::Weak::new());
            tex.inc_direct_bindless_ref();
        }
        let slots: Vec<_> = (0..)
            .zip(&textures)
            .map(|(slot, tex)| (slot, Arc::clone(tex), 0))
            .collect();
        let t0 = Instant::now();
        let mut trim_frames = |range: std::ops::Range<u32>, is_bound: bool| {
            for frame in range {
                h.ctx.advance_frame();
                if is_bound {
                    h.cache.use_direct_array(&slots);
                }
                h.cache
                    .evict_for_vram_pressure_at(t0 + frame * Duration::from_millis(16));
                h.cache.proactive_frame_boundary_demote();
            }
        };

        trim_frames(0..400, true);
        for (i, tex) in textures.iter().enumerate() {
            assert!(!tex.is_evicted_placeholder(), "texture {i}");
            assert!(!tex.is_disposed(), "texture {i}");
            assert!(tex.vram_accounting_size() > 0, "texture {i}");
        }
        // Only the array keeps the render target from being one.
        trim_frames(400..600, false);
        assert!(textures[0].is_evicted_placeholder());
    }

    #[test]
    fn replaced_textures_of_bound_direct_arrays_go_by_their_last_use() {
        use crate::image::TextureSearchFlags;

        // Those that were used lately may be rendered to again, so they stay at first.
        for (unused_frames, is_cached, leaves_at_once) in [
            (4, true, false),
            (4, false, false),
            (10, true, false),
            (10, false, false),
            (40, true, true),
            (40, false, true),
        ] {
            let case = format!("{unused_frames} frames, cached: {is_cached}");
            let mut fx = AliasFixture::new();
            let old = fx.pooled_render_target(0xAB);
            if is_cached {
                fx.cache.lift(&old);
            }
            for _ in 0..unused_frames {
                fx.ctx.advance_frame();
                fx.bind_array(std::slice::from_ref(&old));
            }
            let newer = fx.create_over_all(TextureSearchFlags::DISCARD_DATA);
            newer.signal_modified();
            let is_idle = unused_frames >= super::PLACEHOLDER_SUPERSEDED_IDLE_FRAMES;
            assert_eq!(old.is_marked_superseded(), is_idle, "{case}");
            assert_eq!(old.is_evicted_placeholder(), leaves_at_once, "{case}");
            if leaves_at_once {
                assert!(old.cache_node().is_none(), "{case}");
                continue;
            }

            for _ in unused_frames..super::PLACEHOLDER_SUPERSEDED_IDLE_FRAMES {
                assert_eq!(fx.trim_to_placeholder(&old), 0, "{case}");
                fx.ctx.advance_frame();
                fx.bind_array(std::slice::from_ref(&old));
            }
            assert_eq!(fx.trim_to_placeholder(&old), AliasFixture::SIZE, "{case}");
            assert!(old.is_evicted_placeholder(), "{case}");
            assert!(!old.is_gpu_modified(), "{case}");
            assert_eq!(fx.guest_halves(), [0, 0], "{case}");
        }
    }

    #[test]
    fn reading_memory_as_another_texture_replaces_none_that_shaders_can_sample() {
        use crate::image::TextureSearchFlags;

        for flags in [
            TextureSearchFlags::FOR_SAMPLER,
            TextureSearchFlags::FOR_COPY,
        ] {
            for (is_bound, is_written, is_replaced) in [
                (true, false, false),
                (true, true, true),
                (false, false, true),
            ] {
                let case = format!("{flags:?}, bound: {is_bound}, written: {is_written}");
                let mut fx = AliasFixture::new();
                let old = fx.pooled_render_target(0xAB);
                fx.advance_frames(40);
                if is_bound {
                    fx.bind_array(std::slice::from_ref(&old));
                }
                if is_written {
                    fx.pm
                        .write_tracked_resource(AliasFixture::ADDRESS, &[1; 0x1000]);
                }
                let _newer = fx.create_over_all(flags);
                assert_eq!(old.is_marked_superseded(), is_replaced, "{case}");
                assert_eq!(old.is_evicted_placeholder(), is_replaced, "{case}");
                if !is_replaced {
                    assert_eq!(fx.trim_to_placeholder(&old), 0, "{case}");
                    old.with_host_texture(|host| {
                        let data = ryujinx_graphics_gal::Texture::get_data(host.unwrap());
                        assert!(data.iter().all(|&byte| byte == 0xAB), "{case}");
                    });
                }
            }
        }
    }

    #[test]
    fn textures_are_only_dead_in_arrays_if_others_own_what_they_hold() {
        let mut fx = AliasFixture::new();
        let old = fx.render_target(0xAB);
        old.discard_gpu_modified();
        fx.cache.add_to_index(&old);
        assert!(!fx.cache.is_dead_in_arrays(&old));
        let newer = fx.render_target(0xCD);
        fx.cache.add_to_index(&newer);
        assert!(fx.cache.is_dead_in_arrays(&old));
        assert!(!fx.cache.is_dead_in_arrays(&newer));

        // The guest loads something else there.
        fx.pm
            .write_tracked_resource(AliasFixture::ADDRESS, &[1; 0x1000]);
        assert!(!fx.cache.is_dead_in_arrays(&old));
        old.synchronize_memory();
        assert!(!old.has_tracking_dirty_fast());
        assert!(newer.is_gpu_modified());
        assert!(newer.modified_sequence() > old.modified_sequence());
        assert!(!fx.cache.is_dead_in_arrays(&old));
        newer.signal_modified();
        assert!(fx.cache.is_dead_in_arrays(&old));

        // They share their data from now on.
        Texture::link_view_copy_dependency_opt(&newer, &old, 0, 0, false, false);
        assert!(!fx.cache.is_dead_in_arrays(&old));
    }

    #[test]
    fn full_caches_move_cold_textures_of_bound_arrays_to_system_memory() {
        use std::sync::atomic::Ordering::Relaxed;
        const MIB: u64 = 1024 * 1024;
        const HOT_BYTES: u64 = 128 * MIB;

        // None of it is enough for the trims that make room in any case.
        for (used_mib, host_ram_mib, hot_count, moves) in [
            (8_000, 0, 5, true),
            // The cache keeps to its budget.
            (8_000, 0, 3, false),
            // There is enough VRAM.
            (7_700, 0, 5, false),
            // There is too little system memory.
            (8_000, 15_500, 5, false),
        ] {
            let case = format!("{used_mib} MiB used, {host_ram_mib} MiB RAM, {hot_count} others");
            let mut fx = AliasFixture::new();
            fx.ctx.renderer().used_mib.store(used_mib, Relaxed);
            fx.cache.cache.initialize(512 * MIB, 64 * 1024 * MIB);
            assert_eq!(fx.cache.cache.max_cache_memory_usage(), 512 * MIB);
            fx.cache.host_ram_bytes = host_ram_mib * MIB;

            let cold = fx.pooled_render_target(0xAB);
            fx.cache.lift(&cold);
            fx.advance_frames(super::DEMOTE_RT_IDLE_PROACTIVE);
            let mut textures = vec![Arc::clone(&cold)];
            for i in 0..hot_count {
                let address = 0x20_0000 + 0x1000 * i;
                let tex = Texture::new(
                    Arc::clone(&fx.ctx),
                    Arc::clone(&fx.pm),
                    TextureInfo {
                        gpu_address: address,
                        ..info(4096, 8192, 1, Target::Texture2D, rgba8())
                    },
                    SizeInfo::new_linear(HOT_BYTES as i32),
                    MultiRange::single(address, 0x1000),
                    TextureScaleMode::Undesired,
                );
                tex.create_default_host_texture();
                tex.initialize_group(false, false);
                tex.inc_direct_bindless_ref();
                fx.cache.add_to_index(&tex);
                fx.cache.lift(&tex);
                textures.push(tex);
            }
            fx.bind_array(&textures);
            let cached_bytes = fx.cache.cache.total_size();
            assert_eq!(cached_bytes, hot_count * HOT_BYTES + AliasFixture::SIZE);

            fx.cache.proactive_frame_boundary_demote();
            assert_eq!(cold.is_in_system_memory(), moves, "{case}");
            for tex in &textures[1..] {
                assert!(!tex.is_in_system_memory(), "{case}");
            }
            for tex in &textures {
                assert!(!tex.is_evicted_placeholder(), "{case}");
                assert!(tex.cache_node().is_some(), "{case}");
            }
            assert!(cold.is_gpu_modified(), "{case}");
            cold.with_host_texture(|host| {
                let data = ryujinx_graphics_gal::Texture::get_data(host.unwrap());
                assert_eq!(data.len(), AliasFixture::SIZE as usize, "{case}");
                assert!(data.iter().all(|&byte| byte == 0xAB), "{case}");
            });
        }
    }

    #[test]
    fn placeholders_stay_while_newer_textures_own_their_memory() {
        use crate::image::TextureSearchFlags;
        use std::sync::atomic::Ordering::Relaxed;

        for is_written in [false, true] {
            let mut fx = AliasFixture::new();
            fx.ctx.renderer().used_mib.store(2_000, Relaxed);
            let old = fx.pooled_render_target(0xAB);
            fx.advance_frames(40);
            let newer = fx.create_over_all(TextureSearchFlags::DISCARD_DATA);
            newer.signal_modified();
            assert!(old.is_evicted_placeholder());
            assert!(crate::image::texture::has_evicted_placeholders());
            for _ in 0..20 {
                fx.bind_array(std::slice::from_ref(&old));
                assert!(old.is_evicted_placeholder());
                fx.ctx.advance_frame();
            }

            // Either of these means that shaders may sample it again.
            if is_written {
                let data = vec![0xEF; AliasFixture::SIZE as usize];
                fx.pm.write_tracked_resource(AliasFixture::ADDRESS, &data);
            } else {
                newer.discard_gpu_modified();
            }
            fx.bind_array(std::slice::from_ref(&old));
            assert!(!old.is_evicted_placeholder());
            assert!(!old.is_marked_superseded());
            old.synchronize_memory();
            let expected = if is_written { 0xEF } else { 0 };
            old.with_host_texture(|host| {
                let data = ryujinx_graphics_gal::Texture::get_data(host.unwrap());
                assert_eq!(data.len(), AliasFixture::SIZE as usize);
                assert!(data.iter().all(|&byte| byte == expected));
            });
        }
    }

    #[test]
    fn binding_a_direct_array_restores_its_placeholders_over_several_frames() {
        const SIZE_MIB: i32 = 20;
        let size = SIZE_MIB as usize * 1024 * 1024;
        let mut h = PressureHarness::new(2_000, 11_264, 0);
        h.pm = Arc::new(make_test_physical_memory(size));
        let textures: [_; 4] = std::array::from_fn(|_| {
            let tex = h.make_rgba8_with_memory(0, size as u64, SIZE_MIB);
            tex.inc_direct_bindless_ref();
            tex
        });
        textures[0].mark_superseded();
        for tex in &textures[..3] {
            assert!(tex.evict_to_placeholder(true) > 0);
        }
        let slots: Vec<_> = (0..)
            .zip(&textures)
            .map(|(i, t)| (i, Arc::clone(t), 0))
            .collect();
        let evicted = || {
            let is_evicted = |tex: &Arc<Texture<_>>| tex.is_evicted_placeholder();
            textures.iter().map(is_evicted).collect::<Vec<_>>()
        };

        // Two of them exceed what may be restored in one frame. The superseded one is last.
        for expected in [
            [true, false, true, false],
            [true, false, false, false],
            [false; 4],
        ] {
            h.ctx.advance_frame();
            for _ in 0..3 {
                let promotions = crate::image::texture::host_promotion_count();
                let before = evicted();
                h.cache.use_direct_array(&slots);
                assert_eq!(evicted(), expected);
                // Others that put them into arrays have to notice.
                let is_restored = before != expected;
                let promoted = crate::image::texture::host_promotion_count() != promotions;
                assert_eq!(promoted, is_restored);
            }
        }
        assert!(textures.iter().all(|tex| tex.vram_accounting_size() > 0));

        // None come back while VRAM spills.
        assert!(textures[1].evict_to_placeholder(true) > 0);
        h.ctx.advance_frame();
        h.used_mib
            .store(11_264, std::sync::atomic::Ordering::Relaxed);
        h.spill_bytes
            .store(64 * 1024 * 1024, std::sync::atomic::Ordering::Relaxed);
        h.cache.use_direct_array(&slots);
        assert!(textures[1].is_evicted_placeholder());
    }

    #[test]
    fn direct_restores_are_limited_per_frame_and_keep_the_headroom() {
        use super::DIRECT_RESTORE_MAX_BYTES_PER_FRAME as LIMIT;
        use std::sync::atomic::Ordering::Relaxed;
        const MIB: u64 = 1024 * 1024;

        for budget in [3_300, 11_264] {
            let mut h = PressureHarness::new(budget / 2, budget, 0);
            h.ctx.advance_frame();
            assert!(h.cache.take_direct_restore_budget(LIMIT / 2));
            assert!(h.cache.take_direct_restore_budget(LIMIT / 2));
            assert!(!h.cache.take_direct_restore_budget(MIB));
            h.ctx.advance_frame();
            assert!(
                h.cache.take_direct_restore_budget(LIMIT * 2),
                "large textures must not wait forever"
            );
            assert!(!h.cache.take_direct_restore_budget(MIB));

            // Nothing may come back if it would have to be evicted again.
            h.ctx.advance_frame();
            let full = (0..budget)
                .rfind(|&used| super::vram_deficit_bytes(used, budget) == 0)
                .unwrap();
            h.used_mib.store(full - 7, Relaxed);
            assert!(!h.cache.take_direct_restore_budget(8 * MIB));
            assert!(h.cache.take_direct_restore_budget(4 * MIB));
            assert!(!h.cache.take_direct_restore_budget(4 * MIB));

            h.ctx.advance_frame();
            h.used_mib.store(budget / 2, Relaxed);
            assert!(h.cache.take_direct_restore_budget(MIB));
            h.used_mib.store(budget, Relaxed);
            h.spill_bytes.store(64 * MIB, Relaxed);
            assert!(!h.cache.take_direct_restore_budget(MIB));
        }
    }

    #[test]
    fn proactive_demote_does_not_repeat_fruitless_scans() {
        use std::sync::atomic::Ordering::Relaxed;

        let mut h = PressureHarness::new(9_000, 11_264, 0);
        h.ctx.advance_frame();
        let demote = |h: &mut PressureHarness| {
            h.cache.proactive_frame_boundary_demote();
            let scanned = h.cache.last_proactive_demote_frame == h.ctx.frame_number();
            h.ctx.advance_frame();
            scanned
        };

        assert!(demote(&mut h));
        for _ in 1..super::TRIM_RETRY_FRAMES {
            assert!(!demote(&mut h), "nothing changed");
        }
        assert!(demote(&mut h), "others may be cold by now");

        h.used_mib
            .fetch_add(super::DEMOTE_RETRY_USAGE_MIB - 1, Relaxed);
        assert!(!demote(&mut h));
        h.used_mib.fetch_add(1, Relaxed);
        assert!(demote(&mut h), "VRAM usage changed");

        assert!(!demote(&mut h));
        h.cache.rt_cache_gen += 1;
        assert!(demote(&mut h), "textures changed");

        assert!(!demote(&mut h));
        h.spill_bytes
            .store(super::LARGE_CARD_RECOMPRESS_SPILL_BYTES, Relaxed);
        assert!(demote(&mut h), "more textures are eligible");
    }

    #[test]
    fn spilled_textures_stop_counting_once_there_is_headroom() {
        const MIB: u64 = 1024 * 1024;
        const FRAMES: u64 = super::SPILL_SETTLE_FRAMES;
        let mut spill = super::SpillHistory::default();

        assert_eq!(spill.recent_bytes(100 * MIB, 1, true), 100 * MIB);
        assert_eq!(spill.recent_bytes(100 * MIB, FRAMES, true), 100 * MIB);
        assert_eq!(spill.recent_bytes(100 * MIB, FRAMES + 1, true), 0);
        // Only what is added counts, whether or not there still is headroom.
        assert_eq!(spill.recent_bytes(100 * MIB, FRAMES + 2, false), 0);
        assert_eq!(spill.recent_bytes(130 * MIB, FRAMES + 3, false), 30 * MIB);
        // That does not settle without headroom.
        assert_eq!(spill.recent_bytes(130 * MIB, 3 * FRAMES, false), 30 * MIB);
        assert_eq!(spill.recent_bytes(130 * MIB, 4 * FRAMES, true), 0);
        // Freed textures do not make up for new ones.
        assert_eq!(spill.recent_bytes(10 * MIB, 4 * FRAMES, true), 0);
        assert_eq!(spill.recent_bytes(30 * MIB, 4 * FRAMES, true), 20 * MIB);
    }

    #[test]
    fn tight_mode_ends_when_spilling_does() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;

        const SPILL: u64 = 2 * super::LARGE_CARD_RECOMPRESS_SPILL_BYTES;
        // 71%, which is only too much if VRAM spills.
        let mut h = PressureHarness::new(8_000, 11_264, SPILL);
        let now = Instant::now();
        h.ctx.advance_frame();
        h.cache.make_room_at(now, 0);
        assert!(h.cache.spill_debt.is_some());
        h.cache.proactive_frame_boundary_demote();
        assert_eq!(h.cache.last_proactive_demote_frame, 1);

        for _ in 0..super::SPILL_SETTLE_FRAMES {
            h.ctx.advance_frame();
            h.cache.proactive_frame_boundary_demote();
        }
        let last_scan = h.cache.last_proactive_demote_frame;
        assert_eq!(h.cache.recent_spill_bytes(), 0);
        assert!(h.cache.spill_debt.is_none());
        for _ in 0..2 * super::TRIM_RETRY_FRAMES {
            h.ctx.advance_frame();
            h.cache.proactive_frame_boundary_demote();
        }
        assert_eq!(h.cache.last_proactive_demote_frame, last_scan);

        h.spill_bytes.fetch_add(SPILL, Relaxed);
        h.cache.proactive_frame_boundary_demote();
        assert_eq!(
            h.cache.last_proactive_demote_frame,
            h.ctx.frame_number(),
            "it spills again"
        );
    }

    #[test]
    fn large_discrete_vram_triggers_raise_when_non_spilling_and_stay_tight_on_low_vram_or_spill() {
        const SPILL_BIG: u64 = super::LARGE_CARD_RECOMPRESS_SPILL_BYTES;
        // >= 7,000 MiB (8 GiB & 11 GiB GTX 1080 Ti `9,917 MiB` budget) non-spilling
        // GPUs (and GPUs with only a tiny stale spill < 64 MiB and zero spill_debt)
        // use proactive (72/66%) and mid-frame (78/74%) triggers.
        assert_eq!(
            super::proactive_demote_thresholds_pct(7_000, 0, 0),
            (72, 66)
        );
        assert_eq!(
            super::proactive_demote_thresholds_pct(8_192, 0, 0),
            (72, 66)
        );
        assert_eq!(
            super::proactive_demote_thresholds_pct(9_917, 0, 0),
            (72, 66)
        );
        assert_eq!(
            super::proactive_demote_thresholds_pct(11_264, 0, 0),
            (72, 66)
        );
        assert_eq!(
            super::proactive_demote_thresholds_pct(11_264, 1, 0),
            (72, 66)
        );
        assert_eq!(super::midframe_demote_thresholds_pct(7_000, 0, 0), (78, 74));
        assert_eq!(super::midframe_demote_thresholds_pct(8_192, 0, 0), (78, 74));
        assert_eq!(super::midframe_demote_thresholds_pct(9_917, 0, 0), (78, 74));
        assert_eq!(
            super::midframe_demote_thresholds_pct(11_264, 0, 0),
            (78, 74)
        );
        assert_eq!(
            super::midframe_demote_thresholds_pct(11_264, 1, 0),
            (78, 74)
        );
        assert_eq!(super::sampler_demote_thresholds_pct(8_192, 0, 0), (72, 66));
        assert_eq!(super::sampler_demote_thresholds_pct(9_917, 0, 0), (72, 66));
        assert_eq!(super::sampler_demote_thresholds_pct(11_264, 0, 0), (72, 66));
        assert_eq!(super::sampler_demote_thresholds_pct(11_264, 1, 0), (72, 66));

        // Significant spill (>= 64 MiB), active spill_debt > 0, or < 7,000 MiB card
        // keeps protective 68/78/65% triggers.
        assert_eq!(
            super::proactive_demote_thresholds_pct(11_264, SPILL_BIG, 0),
            (68, 62)
        );
        assert_eq!(
            super::midframe_demote_thresholds_pct(11_264, SPILL_BIG, 0),
            (78, 75)
        );
        assert_eq!(
            super::sampler_demote_thresholds_pct(11_264, SPILL_BIG, 0),
            (65, 62)
        );
        assert_eq!(
            super::proactive_demote_thresholds_pct(11_264, 1, 1),
            (68, 62)
        );
        assert_eq!(
            super::midframe_demote_thresholds_pct(11_264, 1, 1),
            (78, 75)
        );
        assert_eq!(super::sampler_demote_thresholds_pct(11_264, 1, 1), (65, 62));
        assert_eq!(
            super::proactive_demote_thresholds_pct(6_144, 0, 0),
            (68, 62)
        );
        assert_eq!(super::midframe_demote_thresholds_pct(6_144, 0, 0), (78, 75));
        assert_eq!(super::sampler_demote_thresholds_pct(6_144, 0, 0), (65, 62));
        assert_eq!(
            super::proactive_demote_thresholds_pct(4_096, 0, 0),
            (68, 62)
        );
        assert_eq!(super::midframe_demote_thresholds_pct(4_096, 0, 0), (78, 75));
        assert_eq!(super::sampler_demote_thresholds_pct(4_096, 0, 0), (65, 62));

        // RT idle floors: raised (60 / 90) on non-spilling or tiny-stale-spill
        // discrete GPUs; tight (16 / 30) under significant spill, spill_debt > 0,
        // or low-VRAM (<= 4608 MiB).
        assert_eq!(
            PressureLevel::Normal.limits_for(11_264, 0, 0)[1].render_target,
            60
        );
        assert_eq!(
            PressureLevel::Normal.limits_for(11_264, 1, 0)[1].render_target,
            60
        );
        assert_eq!(
            PressureLevel::Normal.limits_for(11_264, SPILL_BIG, 0)[1].render_target,
            16
        );
        assert_eq!(
            PressureLevel::Normal.limits_for(11_264, 1, 1)[1].render_target,
            16
        );
        assert_eq!(
            PressureLevel::Normal.limits_for(4_096, 0, 0)[1].render_target,
            16
        );
        assert_eq!(
            super::demote_rt_idle_frames(EvictionCause::Headroom, 11_264, 0, 0),
            90
        );
        assert_eq!(
            super::demote_rt_idle_frames(EvictionCause::Headroom, 11_264, 1, 0),
            90
        );
        assert_eq!(
            super::demote_rt_idle_frames(EvictionCause::Headroom, 11_264, SPILL_BIG, 0),
            30
        );
        assert_eq!(
            super::demote_rt_idle_frames(EvictionCause::Headroom, 11_264, 1, 1),
            30
        );
        assert_eq!(
            super::demote_rt_idle_frames(EvictionCause::Headroom, 4_096, 0, 0),
            30
        );
    }

    #[test]
    fn budget_9917_mib_hits_large_discrete_thresholds_and_gates_placeholder_evict_below_80_pct() {
        use crate::image::TextureSearchFlags;
        const MIB: u64 = 1024 * 1024;

        // GTX 1080 Ti reported VK_EXT_memory_budget (9,917 MiB) crosses
        // `LARGE_DISCRETE_VRAM_MIN_BUDGET_MIB = 7_000`, while a 4 GiB GTX 1650
        // (4,096 MiB) stays strictly on tight protective thresholds.
        assert_eq!(super::LARGE_DISCRETE_VRAM_MIN_BUDGET_MIB, 7_000);
        assert_eq!(
            super::proactive_demote_thresholds_pct(9_917, 0, 0),
            (72, 66)
        );
        assert_eq!(super::midframe_demote_thresholds_pct(9_917, 0, 0), (78, 74));
        assert_eq!(super::sampler_demote_thresholds_pct(9_917, 0, 0), (72, 66));
        assert_eq!(
            super::proactive_demote_thresholds_pct(4_096, 0, 0),
            (68, 62)
        );
        assert_eq!(super::midframe_demote_thresholds_pct(4_096, 0, 0), (78, 75));
        assert_eq!(super::sampler_demote_thresholds_pct(4_096, 0, 0), (65, 62));

        // On a 9,917 MiB card at 70% VRAM (`6,940 / 9,917`, <= 80%, spilled == 0),
        // incompatible transient RT overlaps are STILL marked superseded (for Tier-0
        // proactive reclaim if VRAM ever crosses 84%) but are NOT stubbed to 1x1x1
        // placeholders immediately!
        let renderer = SysramMockRenderer::new(6_940, 9_917, 0);
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            renderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let d32f = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);

        let mut orphan_rts = Vec::new();
        for i in 0..40i32 {
            let fmt = if i % 2 == 0 { rgba16f } else { d32f };
            let w = 256 + i * 16;
            let h = 256;
            let sz = u64::try_from(w * h * i32::from(fmt.bytes_per_pixel)).unwrap();
            let mut tex_info = info(w, h, 1, Target::Texture2D, fmt);
            tex_info.gpu_address = 0x1000;
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                tex_info,
                SizeInfo::new_linear(sz as i32),
                MultiRange::single(0x1000, sz),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            tex.signal_modified();
            tex.increment_pool_reference(0x9000, i, 0x1000, std::sync::Weak::new());
            tex.inc_direct_bindless_ref();
            tex.touch_used_frame(0);
            cache.add_to_index(&tex);
            orphan_rts.push(tex);
        }

        for _ in 0..10 {
            ctx.advance_frame();
        }
        let mut new_info = info(1024, 512, 1, Target::Texture2D, d32f);
        new_info.gpu_address = 0x1000;
        let _new_rt = cache
            .find_or_create_texture(
                0x1000,
                new_info,
                TextureSearchFlags::DISCARD_DATA,
                Some(MultiRange::single(0x1000, 2 * MIB)),
                0,
            )
            .expect("create new overlapping RT");

        for rt in &orphan_rts {
            assert!(
                rt.is_marked_superseded(),
                "must still mark superseded for Tier-0 proactive reclaim"
            );
            assert!(
                !rt.is_evicted_placeholder(),
                "9917 MiB GPU at <= 80% VRAM must NOT stub transient aliases to placeholders"
            );
        }
    }

    #[test]
    fn transient_alias_cap_stays_32_up_to_88_pct_on_8g_plus_and_overlap_age_floor_is_24() {
        use crate::image::TextureSearchFlags;
        const MIB: u64 = 1024 * 1024;

        // 80% VRAM on 11 GiB with spilled == 0: cap stays 32 so 17 aliases are NOT stubbed.
        let renderer = SysramMockRenderer::new(9_000, 11_264, 0);
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            renderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let d32f = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);

        let mut orphan_rts = Vec::new();
        for i in 0..17i32 {
            let fmt = if i % 2 == 0 { rgba16f } else { d32f };
            let w = 256 + i * 32;
            let h = 256;
            let sz = u64::try_from(w * h * i32::from(fmt.bytes_per_pixel)).unwrap();
            let mut tex_info = info(w, h, 1, Target::Texture2D, fmt);
            tex_info.gpu_address = 0x1000;
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                tex_info,
                SizeInfo::new_linear(sz as i32),
                MultiRange::single(0x1000, sz),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            tex.signal_modified();
            tex.increment_pool_reference(0x9000, i, 0x1000, std::sync::Weak::new());
            tex.inc_direct_bindless_ref();
            tex.touch_used_frame(0);
            cache.add_to_index(&tex);
            orphan_rts.push(tex);
        }

        for _ in 0..10 {
            ctx.advance_frame();
        }
        let mut new_info = info(512, 512, 1, Target::Texture2D, d32f);
        new_info.gpu_address = 0x1000;
        let _new_rt = cache
            .find_or_create_texture(
                0x1000,
                new_info,
                TextureSearchFlags::DISCARD_DATA,
                Some(MultiRange::single(0x1000, MIB)),
                0,
            )
            .expect("create new overlapping RT");

        for rt in &orphan_rts {
            assert!(
                !rt.is_evicted_placeholder(),
                "17 aliases at 80% (<= 88%) non-spilling on 11 GiB must stay retained (cap = 32)"
            );
        }
    }

    #[test]
    fn superseded_state_requires_half_overlap_for_multi_mib_rt() {
        const MIB: u64 = 1024 * 1024;
        let mut h = PressureHarness::new(8_000, 11_264, 0);
        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);

        let make_rt = |h: &mut PressureHarness, addr: u64, size: u64| {
            let mut tex_info = info(1024, 1024, 1, Target::Texture2D, rgba16f);
            tex_info.gpu_address = addr;
            let tex = Texture::new(
                Arc::clone(&h.ctx),
                Arc::clone(&h.pm),
                tex_info,
                SizeInfo::new_linear(size as i32),
                MultiRange::single(addr, size),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            h.cache.add_to_index(&tex);
            tex
        };

        // 16 MiB RT at [0x0..0x100_0000).
        let rt_16m = make_rt(&mut h, 0x0, 16 * MIB);
        rt_16m.signal_modified();
        rt_16m.touch_used_frame(0);

        // 1 MiB (6.25%) and 4 MiB (25%) newer overlapping RTs must NOT declare it superseded.
        let ov_1m = make_rt(&mut h, 0x0, MIB);
        ov_1m.signal_modified();
        ov_1m.touch_used_frame(1);
        assert_eq!(h.cache.superseded_state(&rt_16m), Superseded::No);

        let ov_4m = make_rt(&mut h, 0x10_0000, 4 * MIB);
        ov_4m.signal_modified();
        ov_4m.touch_used_frame(2);
        // Merged union is 5 MiB (< 8 MiB = 50%): still NOT superseded.
        assert_eq!(h.cache.superseded_state(&rt_16m), Superseded::No);

        // Adding an 8 MiB (>= 50%) newer RT supersedes most of the 16 MiB RT.
        let ov_8m = make_rt(&mut h, 0x50_0000, 8 * MIB);
        ov_8m.signal_modified();
        ov_8m.touch_used_frame(3);
        assert_eq!(h.cache.superseded_state(&rt_16m), Superseded::Mostly);
    }

    #[test]
    fn collect_large_block_linear_pa_ranges_caches_by_generation_and_invalidates_on_change() {
        const MIB: u64 = 1024 * 1024;
        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let rgba8 = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let make_bl = |addr: u64, size: u64, is_linear: bool| {
            let mut tex_info = info(512, 512, 1, Target::Texture2D, rgba8);
            tex_info.gpu_address = addr;
            tex_info.is_linear = is_linear;
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                tex_info,
                SizeInfo::new_linear(size as i32),
                MultiRange::single(addr, size),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex
        };

        // Empty cache builds once and hits cache on repeated queries.
        assert_eq!(cache.collect_large_block_linear_pa_ranges(), Vec::new());
        assert_eq!(cache.large_bl_pa_cache.lock().rebuilds, 1);
        assert_eq!(cache.collect_large_block_linear_pa_ranges(), Vec::new());
        assert_eq!(cache.large_bl_pa_cache.lock().rebuilds, 1);

        // Adding a linear texture or < 1 MiB block-linear texture does not bump large_bl_gen.
        let linear_2m = make_bl(0x10_0000, 2 * MIB, true);
        let small_bl = make_bl(0x40_0000, 512 * 1024, false);
        cache.add_to_index(&linear_2m);
        cache.add_to_index(&small_bl);
        assert_eq!(cache.collect_large_block_linear_pa_ranges(), Vec::new());
        assert_eq!(cache.large_bl_pa_cache.lock().rebuilds, 1);

        // Adding two adjacent/overlapping >= 1 MiB block-linear textures bumps large_bl_gen
        // and merges their intervals on next query, then caches across repeat calls.
        let bl_a = make_bl(0x100_0000, 2 * MIB, false);
        let bl_b = make_bl(0x110_0000, 2 * MIB, false);
        let gen0 = cache.large_block_linear_generation();
        cache.add_to_index(&bl_a);
        cache.add_to_index(&bl_b);
        assert!(cache.large_block_linear_generation() > gen0);
        let ranges = cache.collect_large_block_linear_pa_ranges();
        assert_eq!(ranges, vec![(0x100_0000, 0x130_0000)]);
        assert_eq!(cache.large_bl_pa_cache.lock().rebuilds, 2);

        // Repeated queries at the same generation perform 0 rebuilds.
        assert_eq!(
            cache.collect_large_block_linear_pa_ranges(),
            vec![(0x100_0000, 0x130_0000)]
        );
        assert_eq!(cache.large_bl_pa_cache.lock().rebuilds, 2);

        // Removing `bl_b` invalidates the cache and updates the returned intervals.
        assert!(cache.remove_texture_from_cache(&bl_b));
        assert_eq!(
            cache.collect_large_block_linear_pa_ranges(),
            vec![(0x100_0000, 0x120_0000)]
        );
        assert_eq!(cache.large_bl_pa_cache.lock().rebuilds, 3);
    }

    #[test]
    fn sync_sparse_textures_tracks_per_texture_dma_dirty_gen() {
        use crate::memory::{MemoryManager, PteKind};

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let va_a: u64 = 4u64 << 26;
        let va_b: u64 = 20u64 << 26;
        mm.map(0x1_0000, va_a, 0x1_0000, PteKind::Pitch);
        mm.map(0x2_0000, va_b, 0x1_0000, PteKind::Pitch);

        let rgba8 = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let make_sparse_info = |va: u64| {
            let mut ti = info(4096, 4096, 5, Target::Texture2DArray, rgba8);
            ti.gpu_address = va;
            ti
        };
        let info_a = make_sparse_info(va_a);
        let size_a = info_a.calculate_size_info(0);
        let info_b = make_sparse_info(va_b);
        let size_b = info_b.calculate_size_info(0);

        let _sp_a = cache.find_or_create_sparse_texture(info_a, size_a, &mm);
        let _sp_b = cache.find_or_create_sparse_texture(info_b, size_b, &mm);
        assert_eq!(cache.sparse_textures.len(), 2);

        // Settle initial state.
        cache.sync_sparse_textures(&mm, None);

        // DMA write overlapping ONLY sparse texture A bumps A's `dma_dirty_gen`
        // while leaving B's `dma_dirty_gen` untouched.
        cache.invalidate_sparse_va_range(va_a, 0x1_0000);
        assert_eq!(
            cache.sparse_textures[0]
                .dma_dirty_gen
                .load(std::sync::atomic::Ordering::Acquire),
            1
        );
        assert_eq!(
            cache.sparse_textures[1]
                .dma_dirty_gen
                .load(std::sync::atomic::Ordering::Acquire),
            0
        );

        // `sync_sparse_textures` syncs A (`last_dma_dirty_gen` advances to 1) while
        // B remains at 0 and untouched.
        cache.sync_sparse_textures(&mm, None);
        assert_eq!(cache.sparse_textures[0].last_dma_dirty_gen, 1);
        assert_eq!(cache.sparse_textures[1].last_dma_dirty_gen, 0);
    }

    #[test]
    fn make_room_at_midframe_fallback_caps_non_emergency_passes_and_bypasses_on_emergency() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;

        // 15,350 / 16,384 MiB (spilled == 0):
        // - headroom = min(16384 * 22 / 100, 1024) = 1024 -> 15350 + 1024 = 16374 <= 16384
        //   so `vram_deficit_bytes == 0` -> `wanted == 0` (mid-frame fallback path).
        // - 88% trigger = 14,417 MiB -> 933 MiB above trigger, > 2 * 256 MiB batch caps.
        let renderer = SysramMockRenderer::new(15_350, 16_384, 0);
        let used_mib = Arc::clone(&renderer.used_mib);
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            renderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        // Disallow proactive sysram demotion so `reclaim_cold_direct_bindless_with_caps`
        // runs 0-RAM placeholder eviction on Tier-1 cold RTs.
        cache.host_ram_bytes = 15 * GIB;

        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let mut rts = Vec::new();
        for i in 0..8u64 {
            // 2048x2048 RGBA16F at 2.0x scale = 128 MiB each (8 * 128 = 1024 MiB total).
            let addr = 0x1000 + i * 0x2000;
            let mut tex_info = info(2048, 2048, 1, Target::Texture2D, rgba16f);
            tex_info.gpu_address = addr;
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                tex_info,
                SizeInfo::new_linear(2048 * 2048 * 8),
                MultiRange::single(addr, 0x1000),
                TextureScaleMode::Eligible,
            );
            tex.create_default_host_texture();
            tex.set_scale(2.0);
            assert_eq!(tex.vram_accounting_size(), 128 * MIB);
            tex.initialize_group(false, false);
            tex.increment_pool_reference(0x8000, i as i32, addr, std::sync::Weak::new());
            tex.inc_direct_bindless_ref();
            tex.touch_used_frame(0);
            cache.add_to_index(&tex);
            cache.track_pooled(&tex);
            rts.push(tex);
        }

        for _ in 0..100 {
            ctx.advance_frame();
        }
        let ph_count = |rts: &[Arc<Texture<SysramMockRenderer>>]| {
            rts.iter().filter(|t| t.is_evicted_placeholder()).count()
        };

        let t0 = Instant::now();
        // Pass 1: evicts 2 x 128 MiB = 256 MiB (batch cap).
        cache.make_room_at(t0, 0);
        assert_eq!(ph_count(&rts), 2);
        assert_eq!(cache.midframe_ph_passes_count, 1);

        // Pass 2 (same frame): evicts 2 more x 128 MiB = 256 MiB (batch cap).
        cache.make_room_at(t0, 0);
        assert_eq!(ph_count(&rts), 4);
        assert_eq!(cache.midframe_ph_passes_count, 2);

        // Pass 3 (same frame, still non-emergency): blocked by the 2-pass cap.
        cache.make_room_at(t0, 0);
        assert_eq!(
            ph_count(&rts),
            4,
            "non-emergency mid-frame fallback must stop after 2 passes in the same frame"
        );
        assert_eq!(cache.midframe_ph_passes_count, 2);

        // A tiny stale spill (< 64 MiB with spill_debt == 0) must NOT set
        // `emergency` or bypass `MIDFRAME_PH_MAX_PASSES_PER_FRAME`.
        cache.last_observed_spill_bytes = 4 * MIB;
        cache.context.renderer().spill_bytes.store(4 * MIB, Relaxed);
        cache.make_room_at(t0, 0);
        assert_eq!(
            ph_count(&rts),
            4,
            "tiny stale spill (< 64 MiB, spill_debt == 0) must NOT bypass the 2-pass cap"
        );
        assert_eq!(cache.midframe_ph_passes_count, 2);
        cache.context.renderer().spill_bytes.store(0, Relaxed);
        cache.last_observed_spill_bytes = 0;

        // Emergency (`used_mib >= budget_mib`, with `in_flight` covering `deficit` so
        // `wanted == 0`): bypasses the per-frame cap immediately.
        used_mib.store(16_384, Relaxed);
        cache.trim_in_flight = Some(super::TrimInFlight {
            start: t0,
            bytes: 1_536 * MIB,
            used_mib: 16_384,
        });
        cache.proactive_demote_in_flight = None;
        cache.make_room_at(t0, 0);
        assert_eq!(
            ph_count(&rts),
            6,
            "emergency (used_mib >= budget_mib) must bypass the 2-pass per-frame cap"
        );

        // Advancing to the next frame resets the counter so normal passes resume.
        used_mib.store(15_350, Relaxed);
        cache.trim_in_flight = None;
        cache.proactive_demote_in_flight = None;
        ctx.advance_frame();
        cache.make_room_at(t0, 0);
        assert_eq!(ph_count(&rts), 8);
        assert_eq!(cache.midframe_ph_passes_count, 1);
    }

    #[test]
    fn incompatible_overlap_clears_stuck_dirty_flag_on_evicted_placeholder() {
        use crate::image::TextureSearchFlags;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let rgba8 = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let d32f = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);
        let sz = 64 * 64 * 4;
        let mut old_info = info(64, 64, 1, Target::Texture2D, rgba8);
        old_info.gpu_address = 0x1000;
        old_info.is_linear = true;
        old_info.stride = 64 * 4;
        let old_tex = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            old_info,
            SizeInfo::new_linear(sz),
            MultiRange::single(0x1000, sz as u64),
            TextureScaleMode::Undesired,
        );
        old_tex.create_default_host_texture();
        old_tex.initialize_group(false, false);
        old_tex.increment_pool_reference(0x9000, 1, 0x1000, std::sync::Weak::new());
        cache.add_to_index(&old_tex);

        // Evict to 1x1x1 placeholder, then simulate a CPU write dirtying its tracking handle.
        assert!(old_tex.evict_to_placeholder(true) > 0);
        assert!(old_tex.is_evicted_placeholder());
        let _ = old_tex.with_group(crate::image::texture_group::TextureGroup::signal_all_dirty);
        assert!(old_tex.check_modified(false));

        // Creating an incompatible overlapping texture must clear the placeholder's stuck dirty flag.
        let mut new_info = info(128, 32, 1, Target::Texture2D, d32f);
        new_info.gpu_address = 0x1000;
        new_info.is_linear = true;
        new_info.stride = 128 * 4;
        let _new_tex = cache
            .find_or_create_texture(
                0x1000,
                new_info,
                TextureSearchFlags::NONE,
                Some(MultiRange::single(0x1000, sz as u64)),
                0,
            )
            .expect("create incompatible overlapping texture");
        assert!(
            !old_tex.check_modified(false),
            "evicted placeholder's stuck CPU-dirty flag must be cleared on incompatible overlap removal"
        );
    }

    #[test]
    fn direct_bindless_lookup_does_not_resurrect_evicted_placeholder() {
        use crate::image::TextureSearchFlags;

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let rgba8 = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let sz = 64 * 64 * 4;
        let mut tex_info = info(64, 64, 1, Target::Texture2D, rgba8);
        tex_info.gpu_address = 0x2000;
        tex_info.is_linear = true;
        tex_info.stride = 64 * 4;
        let tex = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            tex_info,
            SizeInfo::new_linear(sz),
            MultiRange::single(0x2000, sz as u64),
            TextureScaleMode::Undesired,
        );
        tex.create_default_host_texture();
        tex.initialize_group(false, false);
        tex.increment_pool_reference(0x9000, 1, 0x2000, std::sync::Weak::new());
        cache.add_to_index(&tex);

        // Evict to 1x1x1 placeholder and mark dirty.
        assert!(tex.evict_to_placeholder(true) > 0);
        assert!(tex.is_evicted_placeholder());
        let _ = tex.with_group(crate::image::texture_group::TextureGroup::signal_all_dirty);
        assert!(tex.check_modified(false));

        // Direct bindless lookup must return the existing handle WITHOUT
        // running `synchronize_memory()` or resurrecting VRAM.
        let found_db = cache
            .find_or_create_texture(
                0x2000,
                tex_info,
                TextureSearchFlags::FOR_SAMPLER | TextureSearchFlags::FOR_DIRECT_BINDLESS,
                Some(MultiRange::single(0x2000, sz as u64)),
                0,
            )
            .expect("direct bindless lookup returns existing texture");
        assert!(Arc::ptr_eq(&found_db, &tex));
        assert!(
            tex.is_evicted_placeholder(),
            "FOR_DIRECT_BINDLESS lookup must NEVER resurrect an evicted 1x1x1 placeholder"
        );
        assert!(
            tex.check_modified(false),
            "FOR_DIRECT_BINDLESS lookup must skip synchronize_memory() on evicted placeholders"
        );

        // Normal sampler lookup (without FOR_DIRECT_BINDLESS) MUST promote it back to VRAM.
        let found_normal = cache
            .find_or_create_texture(
                0x2000,
                tex_info,
                TextureSearchFlags::FOR_SAMPLER,
                Some(MultiRange::single(0x2000, sz as u64)),
                0,
            )
            .expect("normal lookup returns existing texture");
        assert!(Arc::ptr_eq(&found_normal, &tex));
        assert!(
            !tex.is_evicted_placeholder(),
            "normal lookup without FOR_DIRECT_BINDLESS must promote evicted placeholder back to VRAM"
        );
    }

    #[test]
    fn wave_21_79a_cold_superseded_rt_evicts_and_direct_bindless_rt_skips_cpu_upload() {
        use crate::image::TextureSearchFlags;
        const MIB: u64 = 1024 * 1024;

        // Well below 70% VRAM on an 11 GiB card (4,000 / 11,264 = 35.5%),
        // with only 2 overlapping aliases (well below `max_transient_aliases = 32`).
        let renderer = SysramMockRenderer::new(4_000, 11_264, 0);
        let ctx = Arc::new(crate::gpu_context::GpuContext::new(
            renderer,
            crate::graphics_config::GraphicsConfig::default(),
            ryujinx_common::configuration::DirtyHacks::default(),
        ));
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x80_0000));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));

        let rgba16f = FormatInfo::new(Format::R16G16B16A16Float, 1, 1, 8, 4);
        let d32f = FormatInfo::new(Format::D32Float, 1, 1, 4, 1);

        // 1. Pooled `db=1` RT untouched for >= 30 frames.
        let mut old_pooled_info = info(256, 256, 1, Target::Texture2D, rgba16f);
        old_pooled_info.gpu_address = 0x1000;
        let old_pooled = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            old_pooled_info,
            SizeInfo::new_linear(256 * 256 * 8),
            MultiRange::single(0x1000, 256 * 256 * 8),
            TextureScaleMode::Undesired,
        );
        old_pooled.create_default_host_texture();
        old_pooled.initialize_group(false, false);
        old_pooled.signal_modified();
        old_pooled.increment_pool_reference(0x9000, 1, 0x1000, std::sync::Weak::new());
        old_pooled.inc_direct_bindless_ref();
        old_pooled.touch_used_frame(0);
        cache.add_to_index(&old_pooled);

        // 2. Cached-only (non-pooled) RT untouched for >= 30 frames (incompatible with 512x512 D32F).
        let mut old_cached_info = info(320, 256, 1, Target::Texture2D, rgba16f);
        old_cached_info.gpu_address = 0x1000;
        let old_cached = Texture::new(
            Arc::clone(&ctx),
            Arc::clone(&pm),
            old_cached_info,
            SizeInfo::new_linear(320 * 256 * 8),
            MultiRange::single(0x1000, 320 * 256 * 8),
            TextureScaleMode::Undesired,
        );
        old_cached.create_default_host_texture();
        old_cached.initialize_group(false, false);
        old_cached.signal_modified();
        old_cached.touch_used_frame(0);
        cache.add_to_deletion_cache(&old_cached);
        cache.add_to_index(&old_cached);

        // Advance 30 frames -> cold-superseded fast path must fire even below 70% VRAM.
        for _ in 0..30 {
            ctx.advance_frame();
        }
        let mut new_info = info(512, 512, 1, Target::Texture2D, d32f);
        new_info.gpu_address = 0x1000;
        let new_rt = cache
            .find_or_create_texture(
                0x1000,
                new_info,
                TextureSearchFlags::FOR_SAMPLER | TextureSearchFlags::FOR_DIRECT_BINDLESS,
                Some(MultiRange::single(0x1000, MIB)),
                0,
            )
            .expect("create direct-bindless depth RT");

        assert!(
            old_pooled.is_marked_superseded(),
            "cold pooled RT must be marked superseded even on direct-bindless depth RT creation"
        );
        assert!(
            old_pooled.is_evicted_placeholder(),
            "cold (>= 30 frames) pooled RT must stub to 1x1x1 placeholder regardless of retain_transient_aliases / vram_over_80"
        );
        assert!(
            old_cached.is_disposed(),
            "cold (>= 30 frames) cached-only RT must be unconditionally evicted"
        );
        // `set_data = false` skipped synchronous CPU upload (`synchronize_memory`)
        // on the new direct-bindless depth RT overlapping GPU-modified CPU-clean RTs.
        use ryujinx_graphics_gal::Texture as _;
        new_rt.with_host_texture(|h| {
            assert_eq!(
                h.unwrap().get_data(),
                Vec::<u8>::new(),
                "direct-bindless depth RT overlapping GPU-modified CPU-clean RTs must call discard_data() instead of CPU upload"
            );
        });
    }

    #[test]
    fn prune_idle_current_data_releases_stale_snapshots_and_preserves_recent() {
        let mut cache = make_cache();
        let ctx = Arc::clone(cache.context());
        ctx.set_gpu_thread();
        let pm = Arc::clone(cache.physical_memory());
        let rgba8 = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let bytes: usize = 64 * 64 * 4;

        let make_lin = |pa: u64, frame: u64| {
            let mut ti = info(64, 64, 1, Target::Texture2D, rgba8);
            ti.gpu_address = pa;
            ti.is_linear = true;
            ti.stride = 64 * 4;
            let tex = Texture::new(
                Arc::clone(&ctx),
                Arc::clone(&pm),
                ti,
                SizeInfo::new_linear(bytes as i32),
                MultiRange::single(pa, bytes as u64),
                TextureScaleMode::Undesired,
            );
            tex.create_default_host_texture();
            tex.initialize_group(false, false);
            tex.touch_used_frame(frame);
            tex
        };

        // Drive two textures past BYTE_COMPARISON_SWITCH_THRESHOLD via `synchronize_full`.
        let idle_tex = make_lin(0x1000, 10);
        let recent_tex = make_lin(0x6000, 150);
        for _ in 0..4 {
            idle_tex.synchronize_full();
            recent_tex.synchronize_full();
        }
        idle_tex.touch_used_frame(10);
        recent_tex.touch_used_frame(150);
        assert!(idle_tex.compared_data().is_some());
        assert!(recent_tex.compared_data().is_some());

        cache.add_to_index(&idle_tex);
        cache.add_to_index(&recent_tex);

        // At frame 200: `idle_tex` (idle 190 >= 180) is pruned; `recent_tex` (idle 50) survives.
        let freed = cache.prune_idle_current_data(200);
        assert!(
            freed >= bytes,
            "expected at least {bytes} freed, got {freed}"
        );
        assert!(idle_tex.compared_data().is_none());
        assert!(recent_tex.compared_data().is_some());
    }

    #[test]
    fn sparse_reuse_cache_lifts_reuses_and_evicts_on_ttl_cap_and_vram_pressure() {
        use super::{SPARSE_REUSE_IDLE_TTL_FRAMES, SparseReuseCache};
        use crate::memory::{MemoryManager, PteKind};

        let ctx = Arc::new(make_test_gpu_context());
        ctx.set_gpu_thread();
        let pm = Arc::new(make_test_physical_memory(0x10_0000));
        let mm = MemoryManager::new(Box::new(Arc::clone(&pm)));
        let mut cache = TextureCache::new(Arc::clone(&ctx), Arc::clone(&pm));
        cache.sparse_reuse = SparseReuseCache::new(2);

        let rgba8 = FormatInfo::new(Format::R8G8B8A8Unorm, 1, 1, 4, 4);
        let make_sparse = |cache: &mut TextureCache<_>, slot: u64| {
            let va = (slot + 1) << 26;
            mm.map(0x1_0000 + slot * 0x1_0000, va, 0x1_0000, PteKind::Pitch);
            let mut ti = info(4096, 4096, 5, Target::Texture2DArray, rgba8);
            ti.gpu_address = va;
            let sz = ti.calculate_size_info(0);
            let tex = cache.find_or_create_sparse_texture(ti, sz, &mm);
            tex.increment_reference_count();
            (tex, ti)
        };

        // 1) Lifting a sole-referenced sparse VT keeps it alive after pool ref drop.
        let (sp_a, info_a) = make_sparse(&mut cache, 0);
        assert!(sp_a.has_one_reference());
        cache.lift_sparse(&sp_a);
        assert!(!sp_a.decrement_pool_reference_from_pool_sync(0x1000, 0));
        assert!(!sp_a.is_disposed());
        assert!(sp_a.is_in_sparse_reuse_cache());
        assert_eq!(cache.sparse_reuse_len(), 1);

        // 2) `find_existing_sparse_texture` hits the parked sparse VT, updates
        //    `last_used_frame`, and `promote_sparse_from_reuse` transfers it
        //    back to pool ownership cleanly.
        for _ in 0..50 {
            ctx.advance_frame();
        }
        let hit = cache
            .find_existing_sparse_texture(&info_a, &mm)
            .expect("sparse reuse cache hit");
        assert!(Arc::ptr_eq(&hit, &sp_a));
        assert_eq!(hit.last_used_frame(), 50);
        hit.increment_reference_count();
        cache.promote_sparse_from_reuse(&hit);
        assert_eq!(cache.sparse_reuse_len(), 0);
        assert!(!hit.is_in_sparse_reuse_cache());
        assert!(!hit.is_disposed());

        // 3) Idle-TTL eviction at `present()` (`proactive_frame_boundary_demote`)
        //    keeps the sparse VT alive until `SPARSE_REUSE_IDLE_TTL_FRAMES` (180),
        //    then evicts and disposes it once idle >= 180 frames.
        cache.lift_sparse(&sp_a);
        assert!(!sp_a.decrement_pool_reference_from_pool_sync(0x1000, 0));
        assert_eq!(cache.sparse_reuse_len(), 1);
        for _ in 0..(SPARSE_REUSE_IDLE_TTL_FRAMES - 1) {
            ctx.advance_frame();
        }
        cache.proactive_frame_boundary_demote();
        assert_eq!(cache.sparse_reuse_len(), 1);
        assert!(!sp_a.is_disposed());
        ctx.advance_frame();
        cache.proactive_frame_boundary_demote();
        assert_eq!(cache.sparse_reuse_len(), 0);
        assert!(
            sp_a.is_disposed(),
            "sparse VT idle for SPARSE_REUSE_IDLE_TTL_FRAMES must be evicted & disposed"
        );

        // 4) Bounded cap (cap = 2) evicts and disposes the oldest entry, and
        //    VRAM pressure trim evicts oldest dormant entries on demand.
        let (sp_b, _) = make_sparse(&mut cache, 1);
        cache.lift_sparse(&sp_b);
        assert!(!sp_b.decrement_pool_reference_from_pool_sync(0x1000, 1));
        ctx.advance_frame();
        let (sp_c, _) = make_sparse(&mut cache, 2);
        cache.lift_sparse(&sp_c);
        assert!(!sp_c.decrement_pool_reference_from_pool_sync(0x1000, 2));
        ctx.advance_frame();
        let (sp_d, _) = make_sparse(&mut cache, 3);
        cache.lift_sparse(&sp_d);
        assert!(!sp_d.decrement_pool_reference_from_pool_sync(0x1000, 3));

        assert_eq!(cache.sparse_reuse_len(), 2);
        assert!(sp_b.is_disposed(), "oldest sparse VT must evict at cap");
        assert!(!sp_c.is_disposed());
        assert!(!sp_d.is_disposed());

        cache.evict_sparse_reuse_for_pressure(1);
        assert_eq!(cache.sparse_reuse_len(), 1);
        assert!(
            sp_c.is_disposed(),
            "pressure trim must evict oldest dormant sparse VT"
        );
        assert!(!sp_d.is_disposed());
    }

    #[test]
    fn prepare_direct_scan_eviction_throttles_0b_under_critical_pressure_and_fires_at_4mib() {
        use std::sync::atomic::Ordering::Relaxed;
        const MIB: u64 = 1024 * 1024;

        // 1) Critical/severe VRAM pressure (GTX 1650 3163/3294 MiB):
        //    first call runs `evict_for_vram_pressure(0)` and arms
        //    `direct_scan_last_pressure_critical = true` + `direct_scan_last_evict_frame`.
        let mut h = PressureHarness::new(3163, 3294, 0);
        h.ctx.advance_frame();
        h.cache.prepare_direct_scan_eviction();
        assert!(h.cache.direct_scan_last_pressure_critical);
        assert_eq!(h.cache.direct_scan_last_evict_frame, h.ctx.frame_number());
        assert_eq!(h.cache.direct_scan_vram_alloc_bytes_unseen, 0);

        // Same-frame calls with < 4 MiB newly allocated (including 0B) MUST
        // throttle and skip `evict_for_vram_pressure(0)`.
        h.cache.direct_scan_vram_alloc_bytes_unseen = 3 * MIB;
        h.cache.prepare_direct_scan_eviction();
        assert_eq!(
            h.cache.direct_scan_vram_alloc_bytes_unseen,
            3 * MIB,
            "critical direct-scan eviction must throttle below 4 MiB unseen allocs"
        );

        // Crossing 4 MiB under critical pressure fires immediately and resets
        // `direct_scan_vram_alloc_bytes_unseen` to 0.
        h.cache.direct_scan_vram_alloc_bytes_unseen = 4 * MIB;
        h.cache.prepare_direct_scan_eviction();
        assert_eq!(
            h.cache.direct_scan_vram_alloc_bytes_unseen, 0,
            "critical direct-scan eviction must fire at >= 4 MiB unseen allocs"
        );

        // New VRAM spill growth bypasses throttling immediately even at 0B.
        h.cache.direct_scan_vram_alloc_bytes_unseen = MIB;
        h.spill_bytes.store(MIB, Relaxed);
        h.cache.prepare_direct_scan_eviction();
        assert_eq!(
            h.cache.direct_scan_vram_alloc_bytes_unseen, 0,
            "new VRAM spill growth must trigger eviction immediately"
        );

        // 2) Non-critical pressure (2800/3294 MiB) uses the 16 MiB threshold.
        let mut h_norm = PressureHarness::new(2800, 3294, 0);
        h_norm.ctx.advance_frame();
        h_norm.cache.prepare_direct_scan_eviction();
        assert!(!h_norm.cache.direct_scan_last_pressure_critical);
        h_norm.cache.direct_scan_vram_alloc_bytes_unseen = 4 * MIB;
        h_norm.cache.prepare_direct_scan_eviction();
        assert_eq!(
            h_norm.cache.direct_scan_vram_alloc_bytes_unseen,
            4 * MIB,
            "non-critical pressure must stay throttled at 4 MiB (< 16 MiB)"
        );
        h_norm.cache.direct_scan_vram_alloc_bytes_unseen = 16 * MIB;
        h_norm.cache.prepare_direct_scan_eviction();
        assert_eq!(
            h_norm.cache.direct_scan_vram_alloc_bytes_unseen, 0,
            "non-critical pressure must fire at >= 16 MiB unseen allocs"
        );
    }
}
