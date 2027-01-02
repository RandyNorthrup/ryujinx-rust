// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Semaphore updater -- GPU semaphore/counter reporting to guest memory.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.Threed.SemaphoreUpdater`.
//!
//! The Payload case writes its value immediately. GPU counter cases
//! (`SamplesPassed`/`PrimitivesGenerated`/transform-feedback) report a query on
//! the renderer, store the event in `CounterCache` (for conditional rendering +
//! unmap invalidation), and queue a deferred write-back via
//! [`MemoryManager::queue_counter_writeback`]; the result + timestamp land in
//! guest memory when [`MemoryManager::flush_counter_writebacks`] runs after the
//! renderer resolves its queries. This is the poll equivalent of C#
//! `ReportCounter`'s async `resultHandler` callback.
//!
//! Note: TextureManager.RenderTargetScale is not yet available (`TextureManager`
//! not ported). `SamplesPassed` uses a default scale of 1.0 until wired.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use ryujinx_graphics_gal::{
    CounterEvent, CounterPollState, CounterType, Renderer, ReportedCounter,
};

use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::types::GpuVa;
use crate::gpu_context::GpuContext;
use crate::memory::counter_cache::{
    COUNTER_KIND_PRIMITIVES_GENERATED, COUNTER_KIND_SAMPLES_PASSED, COUNTER_KIND_TRANSFORM_FEEDBACK,
};
use crate::memory::{MemoryManager, PTE_UNMAPPED};
use crate::synchronization::{HostSyncFlags, try_decode_syncpt_shim};

/// Zero-overhead `RYUJINX_DIAG_STATS=1` breakdown of 3D/Ampere semaphore
/// releases, syncpoint increments, and counter reports (`[diag-sem]`).
pub(crate) mod sem_diag {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    static ENABLED: OnceLock<bool> = OnceLock::new();
    static REL_CNT: AtomicU64 = AtomicU64::new(0);
    static REL_SYNC_NS: AtomicU64 = AtomicU64::new(0);
    static REL_WRITE_NS: AtomicU64 = AtomicU64::new(0);
    static SYNCPT_CNT: AtomicU64 = AtomicU64::new(0);
    static SYNCPT_SYNC_NS: AtomicU64 = AtomicU64::new(0);
    static SYNCPT_CNT_NS: AtomicU64 = AtomicU64::new(0);
    static SYNCPT_CNT_UPD_NS: AtomicU64 = AtomicU64::new(0);
    static SYNCPT_CNT_DRAIN_NS: AtomicU64 = AtomicU64::new(0);
    static SYNCPT_CNT_WR_NS: AtomicU64 = AtomicU64::new(0);
    static SYNCPT_CNT_INC_NS: AtomicU64 = AtomicU64::new(0);
    static CNT_PAYLOAD: AtomicU64 = AtomicU64::new(0);
    static CNT_PAYLOAD_NS: AtomicU64 = AtomicU64::new(0);
    static CNT_HW: AtomicU64 = AtomicU64::new(0);
    static CNT_HW_NS: AtomicU64 = AtomicU64::new(0);
    static CNT_OTHER: AtomicU64 = AtomicU64::new(0);
    static CNT_OTHER_NS: AtomicU64 = AtomicU64::new(0);
    static AMP_REL: AtomicU64 = AtomicU64::new(0);
    static AMP_CNT: AtomicU64 = AtomicU64::new(0);
    static HS_FIRED: AtomicU64 = AtomicU64::new(0);
    static HS_STRICT: AtomicU64 = AtomicU64::new(0);
    static HS_ACTIONS: AtomicU64 = AtomicU64::new(0);
    static HS_MIG_NS: AtomicU64 = AtomicU64::new(0);
    static HS_PRE_NS: AtomicU64 = AtomicU64::new(0);
    static HS_CREATE_NS: AtomicU64 = AtomicU64::new(0);
    static HS_POST_NS: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub fn enabled() -> bool {
        *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
    }

    #[inline]
    pub fn record_host_sync_mig(ns: u64) {
        HS_MIG_NS.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_host_sync(actions: u64, strict: bool, pre_ns: u64, create_ns: u64, post_ns: u64) {
        HS_FIRED.fetch_add(1, Ordering::Relaxed);
        if strict {
            HS_STRICT.fetch_add(1, Ordering::Relaxed);
        }
        HS_ACTIONS.fetch_add(actions, Ordering::Relaxed);
        HS_PRE_NS.fetch_add(pre_ns, Ordering::Relaxed);
        HS_CREATE_NS.fetch_add(create_ns, Ordering::Relaxed);
        HS_POST_NS.fetch_add(post_ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_release(sync_ns: u64, write_ns: u64, is_ampere: bool) {
        REL_CNT.fetch_add(1, Ordering::Relaxed);
        REL_SYNC_NS.fetch_add(sync_ns, Ordering::Relaxed);
        REL_WRITE_NS.fetch_add(write_ns, Ordering::Relaxed);
        if is_ampere {
            AMP_REL.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_syncpt(
        sync_ns: u64,
        cnt_ns: u64,
        upd_ns: u64,
        drain_ns: u64,
        wr_ns: u64,
        inc_ns: u64,
    ) {
        SYNCPT_CNT.fetch_add(1, Ordering::Relaxed);
        SYNCPT_SYNC_NS.fetch_add(sync_ns, Ordering::Relaxed);
        SYNCPT_CNT_NS.fetch_add(cnt_ns, Ordering::Relaxed);
        SYNCPT_CNT_UPD_NS.fetch_add(upd_ns, Ordering::Relaxed);
        SYNCPT_CNT_DRAIN_NS.fetch_add(drain_ns, Ordering::Relaxed);
        SYNCPT_CNT_WR_NS.fetch_add(wr_ns, Ordering::Relaxed);
        SYNCPT_CNT_INC_NS.fetch_add(inc_ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_counter_payload(ns: u64) {
        CNT_PAYLOAD.fetch_add(1, Ordering::Relaxed);
        CNT_PAYLOAD_NS.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_counter_hw(ns: u64) {
        CNT_HW.fetch_add(1, Ordering::Relaxed);
        CNT_HW_NS.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_counter_other(ns: u64) {
        CNT_OTHER.fetch_add(1, Ordering::Relaxed);
        CNT_OTHER_NS.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_ampere_counter() {
        AMP_CNT.fetch_add(1, Ordering::Relaxed);
    }

    /// Emits `[diag-sem]` summary when `RYUJINX_DIAG_STATS=1` and resets
    /// accumulated counters so multi-channel drops never double-count.
    pub fn dump() {
        if !enabled() {
            return;
        }
        let rel = REL_CNT.swap(0, Ordering::Relaxed);
        let syncpt = SYNCPT_CNT.swap(0, Ordering::Relaxed);
        let payload = CNT_PAYLOAD.swap(0, Ordering::Relaxed);
        let hw = CNT_HW.swap(0, Ordering::Relaxed);
        let other = CNT_OTHER.swap(0, Ordering::Relaxed);
        let hs_fired = HS_FIRED.swap(0, Ordering::Relaxed);
        if rel == 0 && syncpt == 0 && payload == 0 && hw == 0 && other == 0 && hs_fired == 0 {
            return;
        }
        let rel_sync_ms = REL_SYNC_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let rel_write_ms = REL_WRITE_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let sp_sync_ms = SYNCPT_SYNC_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let sp_cnt_ms = SYNCPT_CNT_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let sp_upd_ms = SYNCPT_CNT_UPD_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let sp_drain_ms = SYNCPT_CNT_DRAIN_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let sp_wr_ms = SYNCPT_CNT_WR_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let sp_inc_ms = SYNCPT_CNT_INC_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let payload_ms = CNT_PAYLOAD_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let hw_ms = CNT_HW_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let other_ms = CNT_OTHER_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let amp_rel = AMP_REL.swap(0, Ordering::Relaxed);
        let amp_cnt = AMP_CNT.swap(0, Ordering::Relaxed);
        let hs_strict = HS_STRICT.swap(0, Ordering::Relaxed);
        let hs_acts = HS_ACTIONS.swap(0, Ordering::Relaxed);
        let hs_mig_ms = HS_MIG_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let hs_pre_ms = HS_PRE_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let hs_create_ms = HS_CREATE_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        let hs_post_ms = HS_POST_NS.swap(0, Ordering::Relaxed) as f64 / 1_000_000.0;
        eprintln!(
            "[diag-sem] rel={rel}(sync={rel_sync_ms:.1}ms,wr={rel_write_ms:.1}ms,amp={amp_rel}) syncpt={syncpt}(sync={sp_sync_ms:.1}ms,cnt={sp_cnt_ms:.1}ms(upd={sp_upd_ms:.1},drain={sp_drain_ms:.1},wr={sp_wr_ms:.1},inc={sp_inc_ms:.1})) cnt_pay={payload}({payload_ms:.1}ms) cnt_hw={hw}({hw_ms:.1}ms) cnt_oth={other}({other_ms:.1}ms) amp_cnt={amp_cnt} | host_sync: fired={hs_fired}(strict={hs_strict},acts={hs_acts}) mig={hs_mig_ms:.1}ms pre={hs_pre_ms:.1}ms create={hs_create_ms:.1}ms post={hs_post_ms:.1}ms"
        );
    }
}

/// Number of 4 KiB pages cached per [`ReportPageCache`] instance as already
/// registered in [`MemoryManager::mark_report_page`].
const REPORT_PAGE_CACHE_LEN: usize = 256;

/// Number of 4 KiB pages in the fallback TLS cache (used only by standalone
/// callers without a channel-owned [`ReportPageCache`], e.g. compute/tests).
const REPORT_PAGE_TLS_CACHE_LEN: usize = 64;

#[derive(Clone, Copy)]
struct ReportPageCacheEntry {
    mm_id: u64,
    va_page: u64,
    l0_gen: u64,
    page_pa: u64,
}

impl ReportPageCacheEntry {
    const EMPTY: Self = Self {
        mm_id: u64::MAX,
        va_page: u64::MAX,
        l0_gen: u64::MAX,
        page_pa: PTE_UNMAPPED,
    };
}

/// Result of [`ReportPageCache::try_reuse_counter`]: either an already
/// resolved counter value written directly to guest RAM, or a shared handle to
/// an in-flight counter event registered directly in `CounterCache` with zero
/// `BatchStream` command or `gal-render` work.
enum ReusedCounter {
    Ready(u64),
    Pending(Arc<dyn CounterEvent>),
}

/// Cached outcome of the most recent hardware counter report for one kind,
/// allowing consecutive `REPORT_COUNTER` calls with zero intervening draws
/// (`REUSE_COUNTER_*`) to write `{val, ticks}` directly once resolved or share
/// the pending event handle while in flight with zero `BatchStream` traffic.
enum CachedCounterEvent {
    Ready(u64),
    Pending(Arc<dyn CounterEvent>),
}

struct CachedCounterReport {
    divisor_bits: u32,
    event: CachedCounterEvent,
}

impl Drop for CachedCounterReport {
    fn drop(&mut self) {
        if let CachedCounterEvent::Pending(ev) =
            std::mem::replace(&mut self.event, CachedCounterEvent::Ready(0))
        {
            ev.recycle();
        }
    }
}

/// Direct-mapped 256-entry 4 KiB report/semaphore page cache owned by
/// [`ThreeDClass`](super::threed_class::ThreeDClass), validated per 64 MiB L0
/// slot (`l0_generation`) with an inline 1-entry MRU hit fast path to avoid
/// global `remap_generation` invalidations and hash/pointer-chase overhead on
/// repeated semaphore/payload reports. Also caches the most recent hardware
/// counter report per kind (`0..3`) for zero-draw counter reuse.
pub(crate) struct ReportPageCache {
    last: ReportPageCacheEntry,
    entries: Box<[ReportPageCacheEntry; REPORT_PAGE_CACHE_LEN]>,
    last_reported_event: [Option<CachedCounterReport>; 3],
}

impl ReportPageCache {
    /// Creates an empty report-page cache.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            last: ReportPageCacheEntry::EMPTY,
            entries: Box::new([ReportPageCacheEntry::EMPTY; REPORT_PAGE_CACHE_LEN]),
            last_reported_event: [None, None, None],
        }
    }

    /// Clears the cached hardware counter report for `kind_idx` (`0..3`),
    /// recycling any pending event handle.
    #[inline]
    pub(crate) fn clear_cached_counter_kind(&mut self, kind_idx: usize) {
        if let Some(slot) = self.last_reported_event.get_mut(kind_idx) {
            *slot = None;
        }
    }

    /// Clears all cached hardware counter reports across all 3 kinds (e.g. on draw).
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn clear_all_cached_counters(&mut self) {
        self.last_reported_event = [None, None, None];
    }

    /// Attempts to reuse a cached hardware counter report for `kind_idx` when
    /// zero draws occurred since the previous report and `divisor` matches.
    ///
    /// Upgrades resolved `Pending` handles to `Ready(val)`, clears invalidated
    /// handles, and shares unresolved in-flight handles via
    /// [`CounterEvent::share_pending`] so repeat reports bypass `BatchStream`
    /// and `gal-render` completely.
    #[inline]
    fn try_reuse_counter(&mut self, kind_idx: usize, divisor: f32) -> Option<ReusedCounter> {
        let slot = self.last_reported_event.get_mut(kind_idx)?;
        let entry = slot.as_ref()?;
        if entry.divisor_bits != divisor.to_bits() {
            return None;
        }
        match &entry.event {
            CachedCounterEvent::Ready(val) => Some(ReusedCounter::Ready(*val)),
            CachedCounterEvent::Pending(ev) => match ev.poll_if_valid() {
                CounterPollState::Invalid => {
                    *slot = None;
                    None
                }
                CounterPollState::Ready(val) => {
                    *slot = Some(CachedCounterReport {
                        divisor_bits: divisor.to_bits(),
                        event: CachedCounterEvent::Ready(val),
                    });
                    Some(ReusedCounter::Ready(val))
                }
                CounterPollState::Pending => ev.share_pending().map(ReusedCounter::Pending),
            },
        }
    }

    /// Upgrades any resolved `Pending(ev)` entries in `last_reported_event` to
    /// `Ready(val)` (and clears invalidated entries) so trailing `CounterEvent`
    /// handles drop their extra `Arc` reference and recycle cleanly on
    /// syncpoint boundaries.
    #[inline]
    pub(crate) fn upgrade_resolved_cached_counters(&mut self) {
        for slot in &mut self.last_reported_event {
            let Some(entry) = slot.as_ref() else {
                continue;
            };
            if let CachedCounterEvent::Pending(ev) = &entry.event {
                match ev.poll_if_valid() {
                    CounterPollState::Pending => {}
                    CounterPollState::Invalid => {
                        *slot = None;
                    }
                    CounterPollState::Ready(val) => {
                        let divisor_bits = entry.divisor_bits;
                        *slot = Some(CachedCounterReport {
                            divisor_bits,
                            event: CachedCounterEvent::Ready(val),
                        });
                    }
                }
            }
        }
    }

    /// Records the most recent hardware counter report for `kind_idx`.
    #[inline]
    fn record_reported_counter(
        &mut self,
        kind_idx: usize,
        divisor: f32,
        reported: &ReportedCounter,
    ) {
        if let Some(slot) = self.last_reported_event.get_mut(kind_idx) {
            let event = match reported {
                ReportedCounter::Ready(val) => CachedCounterEvent::Ready(*val),
                ReportedCounter::Pending(ev) => CachedCounterEvent::Pending(Arc::clone(ev)),
            };
            *slot = Some(CachedCounterReport {
                divisor_bits: divisor.to_bits(),
                event,
            });
        }
    }

    /// Marks the 64 KiB physical pool containing `gpu_va` as an NVN report /
    /// semaphore pool and returns `page_pa`, validated against the enclosing
    /// 64 MiB L0 slot's `l0_generation` so unrelated GPU VA remaps never
    /// invalidate cached report pages.
    #[inline]
    pub(crate) fn mark_and_translate(
        &mut self,
        memory_manager: &MemoryManager,
        gpu_va: u64,
    ) -> u64 {
        let va_page = gpu_va & !0xFFF;
        if (va_page >> 40) != 0 {
            return PTE_UNMAPPED;
        }
        let mm_id = memory_manager.id();
        let l0_gen = memory_manager.l0_generation((va_page >> 26) as usize);
        let last = self.last;
        if last.mm_id == mm_id && last.va_page == va_page && last.l0_gen == l0_gen {
            return last.page_pa;
        }
        const { assert!(REPORT_PAGE_CACHE_LEN == 256) };
        let slot = ((va_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize;
        let entry = self.entries[slot];
        if entry.mm_id == mm_id && entry.va_page == va_page && entry.l0_gen == l0_gen {
            self.last = entry;
            return entry.page_pa;
        }
        memory_manager.mark_report_page(gpu_va);
        let page_pa = memory_manager.translate(va_page);
        let fresh = ReportPageCacheEntry {
            mm_id,
            va_page,
            l0_gen,
            page_pa,
        };
        self.entries[slot] = fresh;
        self.last = fresh;
        page_pa
    }
}

/// Marks the 64 KiB physical pool containing `gpu_va` as an NVN report /
/// semaphore pool and returns `page_pa` (the translated physical base address
/// of the 4 KiB page containing `gpu_va`, or `PTE_UNMAPPED` if unmapped).
/// Uses `page_cache` when provided, falling back to a `Cell`-based TLS table
/// for standalone/compute callers.
#[inline]
fn mark_report_page_cached(
    memory_manager: &MemoryManager,
    gpu_va: u64,
    page_cache: Option<&mut ReportPageCache>,
) -> u64 {
    if let Some(cache) = page_cache {
        return cache.mark_and_translate(memory_manager, gpu_va);
    }
    let va_page = gpu_va & !0xFFF;
    if (va_page >> 40) != 0 {
        return PTE_UNMAPPED;
    }
    type TlsReportEntry = std::cell::Cell<ReportPageCacheEntry>;
    std::thread_local! {
        static CACHE: [TlsReportEntry; REPORT_PAGE_TLS_CACHE_LEN] = const {
            [const { TlsReportEntry::new(ReportPageCacheEntry::EMPTY) }; REPORT_PAGE_TLS_CACHE_LEN]
        };
    }
    let mm_id = memory_manager.id();
    let l0_gen = memory_manager.l0_generation((va_page >> 26) as usize);
    const { assert!(REPORT_PAGE_TLS_CACHE_LEN == 64) };
    let slot = ((va_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize;
    let hit = CACHE.with(|cache| {
        let entry = cache[slot].get();
        (entry.mm_id == mm_id && entry.va_page == va_page && entry.l0_gen == l0_gen)
            .then_some(entry.page_pa)
    });
    if let Some(page_pa) = hit {
        return page_pa;
    }
    memory_manager.mark_report_page(gpu_va);
    let page_pa = memory_manager.translate(va_page);
    CACHE.with(|cache| {
        cache[slot].set(ReportPageCacheEntry {
            mm_id,
            va_page,
            l0_gen,
            page_pa,
        });
    });
    page_pa
}

/// Counter type for GPU counter reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[allow(dead_code)]
enum ResetCounterType {
    SamplesPassed = 1,
    ZcullStats = 2,
    TransformFeedbackPrimitivesWritten = 0x10,
    InputVertices = 0x12,
    InputPrimitives = 0x13,
    VertexShaderInvocations = 0x15,
    TessControlShaderInvocations = 0x16,
    TessEvaluationShaderInvocations = 0x17,
    TessEvaluationShaderPrimitives = 0x18,
    GeometryShaderInvocations = 0x1a,
    GeometryShaderPrimitives = 0x1b,
    ClipperInputPrimitives = 0x1c,
    ClipperOutputPrimitives = 0x1d,
    FragmentShaderInvocations = 0x1e,
    PrimitivesGenerated = 0x1f,
}

/// Counter type for GPU counter reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[allow(dead_code)]
enum ReportCounterType {
    Payload = 0,
    InputVertices = 1,
    InputPrimitives = 3,
    VertexShaderInvocations = 5,
    GeometryShaderInvocations = 7,
    GeometryShaderPrimitives = 9,
    ZcullStats0 = 0xa,
    TransformFeedbackPrimitivesWritten = 0xb,
    ZcullStats1 = 0xc,
    ZcullStats2 = 0xe,
    ClipperInputPrimitives = 0xf,
    ZcullStats3 = 0x10,
    ClipperOutputPrimitives = 0x11,
    PrimitivesGenerated = 0x12,
    FragmentShaderInvocations = 0x13,
    SamplesPassed = 0x15,
    TransformFeedbackOffset = 0x1a,
    TessControlShaderInvocations = 0x1b,
    TessEvaluationShaderInvocations = 0x1d,
    TessEvaluationShaderPrimitives = 0x1f,
}

/// Packed GPU counter data (including GPU timestamp) written to memory.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct CounterData {
    /// Counter value.
    pub counter: u64,
    /// GPU timestamp at the time of reporting.
    pub timestamp: u64,
}

impl CounterData {
    /// The data as it is in guest memory.
    fn to_le_bytes(self) -> [u8; 16] {
        let mut bytes = [0u8; 16];
        bytes[0..8].copy_from_slice(&self.counter.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.timestamp.to_le_bytes());
        bytes
    }
}

/// Resets the value of an internal GPU counter back to zero.
///
/// Caller provides the raw method argument and a reference to the GPU
/// context (which owns the renderer).
pub fn reset_counter<R: Renderer>(context: &GpuContext<R>, argument: i32) {
    let type_val = argument as u32;
    match type_val {
        1 => context.renderer().reset_counter(CounterType::SamplesPassed),
        0x1f => context
            .renderer()
            .reset_counter(CounterType::PrimitivesGenerated),
        0x10 => context
            .renderer()
            .reset_counter(CounterType::TransformFeedbackPrimitivesWritten),
        _ => {}
    }
}

/// Minimum wall-clock interval between forced `STRICT_SYNCPOINT | FORCE`
/// submissions triggered solely by `POLLED_BDA` dispatches when no recent
/// compute readback stall occurred (`2 ms`).
const POLLED_BDA_RELAXED_INTERVAL_NS: u64 = 2_000_000;
/// Tighter pacing interval for `POLLED_BDA` when a compute/BDA readback stall
/// occurred within the last 4 frames (`250 us`).
const POLLED_BDA_URGENT_INTERVAL_NS: u64 = 250_000;
/// Frame window for checking recent compute/BDA readback stalls.
const POLLED_BDA_STALL_FRAME_WINDOW: u64 = 4;

/// Process-monotonic nanosecond clock (`>= 1`) for `POLLED_BDA` pacing.
#[inline]
fn polled_bda_now_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let base = EPOCH.get_or_init(Instant::now);
    u64::try_from(base.elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .max(1)
}

/// Whether the GPU was given counter queries whose results the guest polls for.
///
/// Real GPU hardware counter reports always escalate the very next syncpoint
/// increment immediately to `STRICT_SYNCPOINT | FORCE`.
struct PolledResults(AtomicBool);

impl PolledResults {
    fn note(&self) {
        if !self.0.load(Ordering::Acquire) {
            self.0.store(true, Ordering::Release);
        }
    }

    /// Flags to create the host sync of a syncpoint increment with.
    #[cfg(test)]
    fn take_syncpoint_flags(&self) -> HostSyncFlags {
        if self.0.swap(false, Ordering::AcqRel) {
            HostSyncFlags::STRICT_SYNCPOINT | HostSyncFlags::FORCE
        } else {
            HostSyncFlags::SYNCPOINT
        }
    }
}

/// Paced submission tracker for global-BDA-writing compute dispatches.
///
/// Unlike hardware counter queries (`POLLED_COUNTER`), high-frequency BDA
/// compute dispatches sharing a frame should not force a `STRICT` `vkQueueSubmit`
/// on every intra-frame syncpoint shim. Escalation to
/// `STRICT_SYNCPOINT | FORCE` runs on frame changes, active compute readback
/// stalls (`250 us`), or once `>= 2 ms` has elapsed since the previous strict
/// BDA submission; non-escalated syncpoints return `HostSyncFlags::SYNCPOINT`
/// (preserving tracked-buffer arming while keeping `pending == true` until the
/// pacing window elapses).
struct PolledBda {
    pending: AtomicBool,
    noted_frame: AtomicU64,
    last_strict_frame: AtomicU64,
    last_strict_ns: AtomicU64,
}

impl PolledBda {
    const fn new() -> Self {
        Self {
            pending: AtomicBool::new(false),
            noted_frame: AtomicU64::new(0),
            last_strict_frame: AtomicU64::new(u64::MAX),
            last_strict_ns: AtomicU64::new(0),
        }
    }

    #[inline]
    fn note(&self, cur_frame: u64) {
        if self.noted_frame.load(Ordering::Relaxed) != cur_frame {
            self.noted_frame.store(cur_frame, Ordering::Relaxed);
        }
        if !self.pending.load(Ordering::Acquire) {
            self.pending.store(true, Ordering::Release);
        }
    }
}

/// Evaluates syncpoint submission flags from separate `POLLED_COUNTER`
/// (immediate `STRICT_SYNCPOINT | FORCE`) and `POLLED_BDA` (paced `2 ms` /
/// `250 us` on recent stall / immediate on frame change) trackers.
#[inline]
fn take_polled_syncpoint_flags(
    counter: &PolledResults,
    bda: &PolledBda,
    cur_frame: u64,
    now_ns: u64,
    recent_compute_stall: bool,
) -> HostSyncFlags {
    if counter.0.swap(false, Ordering::AcqRel) {
        // A forced strict submit flushes all queued GPU work, including any
        // pending BDA writes recorded earlier on the shared command stream.
        if bda.pending.load(Ordering::Relaxed) {
            bda.pending.store(false, Ordering::Release);
            bda.last_strict_frame.store(cur_frame, Ordering::Release);
            bda.last_strict_ns.store(now_ns, Ordering::Release);
        }
        return HostSyncFlags::STRICT_SYNCPOINT | HostSyncFlags::FORCE;
    }
    if !bda.pending.load(Ordering::Acquire) {
        return HostSyncFlags::SYNCPOINT;
    }
    let last_frame = bda.last_strict_frame.load(Ordering::Acquire);
    let last_ns = bda.last_strict_ns.load(Ordering::Acquire);
    let min_interval_ns = if recent_compute_stall {
        POLLED_BDA_URGENT_INTERVAL_NS
    } else {
        POLLED_BDA_RELAXED_INTERVAL_NS
    };
    let frame_changed = last_frame == u64::MAX || cur_frame != last_frame;
    let interval_elapsed = last_ns == 0 || now_ns.saturating_sub(last_ns) >= min_interval_ns;
    if frame_changed || interval_elapsed {
        bda.pending.store(false, Ordering::Release);
        bda.last_strict_frame.store(cur_frame, Ordering::Release);
        bda.last_strict_ns.store(now_ns, Ordering::Release);
        HostSyncFlags::STRICT_SYNCPOINT | HostSyncFlags::FORCE
    } else {
        HostSyncFlags::SYNCPOINT
    }
}

/// Shared hardware-counter polled-results flag (immediate `STRICT | FORCE`).
static POLLED_COUNTER: PolledResults = PolledResults(AtomicBool::new(false));
/// Shared global-BDA compute polled-results tracker (paced `2 ms` / `250 us` / frame).
static POLLED_BDA: PolledBda = PolledBda::new();

/// Notes that a real GPU hardware counter query was recorded, so the very next
/// syncpoint increment immediately escalates to `STRICT_SYNCPOINT | FORCE`.
pub(crate) fn note_polled_results() {
    POLLED_COUNTER.note();
}

/// Notes that a global-BDA-writing compute dispatch was recorded on `cur_frame`,
/// arming paced `POLLED_BDA` submission escalation.
#[inline]
pub(crate) fn note_polled_bda(cur_frame: u64) {
    POLLED_BDA.note(cur_frame);
}

/// Returns `true` when `note_polled_results` is already armed for the next
/// syncpoint increment.
#[inline]
#[allow(dead_code)]
pub(crate) fn has_pending_polled_results() -> bool {
    POLLED_COUNTER.0.load(Ordering::Relaxed)
}

/// Flags to create the host sync of a syncpoint increment on `cur_frame`.
///
/// `POLLED_COUNTER` escalates immediately to `STRICT_SYNCPOINT | FORCE`;
/// `POLLED_BDA` escalates on frame change, active readback stall (`250 us`),
/// or `>= 2 ms` since the last strict BDA submit, otherwise returning
/// `HostSyncFlags::SYNCPOINT` (preserving tracked-buffer arming without
/// forcing a mid-frame `vkQueueSubmit`).
#[inline]
pub(crate) fn syncpoint_sync_flags_for_frame(cur_frame: u64) -> HostSyncFlags {
    let recent_stall = crate::memory::buffer::had_recent_compute_readback_stall(
        cur_frame,
        POLLED_BDA_STALL_FRAME_WINDOW,
    );
    take_polled_syncpoint_flags(
        &POLLED_COUNTER,
        &POLLED_BDA,
        cur_frame,
        polled_bda_now_ns(),
        recent_stall,
    )
}

/// Flags to create the host sync of a syncpoint increment with (using the most
/// recently noted BDA frame when the caller does not pass `cur_frame`).
pub(crate) fn syncpoint_sync_flags() -> HostSyncFlags {
    syncpoint_sync_flags_for_frame(POLLED_BDA.noted_frame.load(Ordering::Relaxed))
}

/// Number of address-space slots in the thread-local empty-counter drain cache.
const EMPTY_COUNTER_DRAIN_SLOTS: usize = 4;

#[derive(Clone, Copy)]
struct EmptyCounterDrainStamp {
    mm_id: u64,
    insert_gen: u64,
    remap_gen: u64,
}

impl EmptyCounterDrainStamp {
    const EMPTY: Self = Self {
        mm_id: u64::MAX,
        insert_gen: u64::MAX,
        remap_gen: u64::MAX,
    };
}

#[derive(Clone, Copy)]
struct LiveCounterDrainStamp {
    mm_id: u64,
    resolved_gen: u64,
    immediate_gen: u64,
    remap_gen: u64,
    last_sync: u64,
    last_insert_gen: u64,
    poll_stride: u8,
}

impl LiveCounterDrainStamp {
    const EMPTY: Self = Self {
        mm_id: u64::MAX,
        resolved_gen: u64::MAX,
        immediate_gen: u64::MAX,
        remap_gen: u64::MAX,
        last_sync: u64::MAX,
        last_insert_gen: u64::MAX,
        poll_stride: 0,
    };
}

/// Checks the thread-local live-counter drain stamp BEFORE calling
/// `renderer.update_counters()`, returning `true` only when `update_counters()`
/// should run (generations disabled, immediate-ready pending, any of
/// `(resolved_gen, immediate_gen, remap_gen, cur_sync, insert_gen)` changed,
/// or every 64th call as a periodic timeline-poll backstop).
#[inline]
fn should_poll_live_counters(
    mm_id: u64,
    resolved_gen: u64,
    immediate_gen: u64,
    remap_gen: u64,
    cur_sync: u64,
    insert_gen: u64,
    has_immediate_ready: bool,
) -> bool {
    if resolved_gen == u64::MAX || immediate_gen == u64::MAX || has_immediate_ready {
        return true;
    }
    std::thread_local! {
        static LIVE_POLL_STAMPS: [std::cell::Cell<LiveCounterDrainStamp>; EMPTY_COUNTER_DRAIN_SLOTS] = const {
            [
                std::cell::Cell::new(LiveCounterDrainStamp::EMPTY),
                std::cell::Cell::new(LiveCounterDrainStamp::EMPTY),
                std::cell::Cell::new(LiveCounterDrainStamp::EMPTY),
                std::cell::Cell::new(LiveCounterDrainStamp::EMPTY),
            ]
        };
    }
    let slot = (mm_id as usize) & (EMPTY_COUNTER_DRAIN_SLOTS - 1);
    LIVE_POLL_STAMPS.with(|stamps| {
        let cell = &stamps[slot];
        let mut cur = cell.get();
        if cur.mm_id == mm_id
            && cur.resolved_gen == resolved_gen
            && cur.immediate_gen == immediate_gen
            && cur.remap_gen == remap_gen
            && cur.last_sync == cur_sync
            && cur.last_insert_gen == insert_gen
        {
            let next_stride = cur.poll_stride.wrapping_add(1) & 63;
            cur.poll_stride = next_stride;
            cell.set(cur);
            return next_stride == 0;
        }
        cell.set(LiveCounterDrainStamp {
            mm_id,
            resolved_gen,
            immediate_gen,
            remap_gen,
            last_sync: cur_sync,
            last_insert_gen: insert_gen,
            poll_stride: 0,
        });
        true
    })
}

/// Returns `true` when `has_immediate_ready` is set, at least one of
/// `(mm_id, resolved_gen, immediate_gen, remap_gen)` advanced since the last
/// live-counter drain on this thread, or the backend reports `u64::MAX`
/// (generation tracking disabled), letting `increment_syncpoint` skip
/// [`flush_counter_writebacks_to_journal`] in O(1) when nothing changed.
///
/// Newly inserted unresolved GPU queries bump `event_insert_gen()` without
/// resolving older queries; pre-resolved inserts push into `immediate_ready`,
/// so `event_insert_gen()` is intentionally omitted here.
#[inline]
fn should_drain_live_counter_writebacks(
    mm_id: u64,
    resolved_gen: u64,
    immediate_gen: u64,
    remap_gen: u64,
    has_immediate_ready: bool,
) -> bool {
    if resolved_gen == u64::MAX || immediate_gen == u64::MAX {
        return true;
    }
    std::thread_local! {
        static LIVE_DRAIN_STAMPS: [std::cell::Cell<LiveCounterDrainStamp>; EMPTY_COUNTER_DRAIN_SLOTS] = const {
            [
                std::cell::Cell::new(LiveCounterDrainStamp::EMPTY),
                std::cell::Cell::new(LiveCounterDrainStamp::EMPTY),
                std::cell::Cell::new(LiveCounterDrainStamp::EMPTY),
                std::cell::Cell::new(LiveCounterDrainStamp::EMPTY),
            ]
        };
    }
    let slot = (mm_id as usize) & (EMPTY_COUNTER_DRAIN_SLOTS - 1);
    LIVE_DRAIN_STAMPS.with(|stamps| {
        let cell = &stamps[slot];
        let cur = cell.get();
        if cur.mm_id == mm_id
            && !has_immediate_ready
            && cur.resolved_gen == resolved_gen
            && cur.immediate_gen == immediate_gen
            && cur.remap_gen == remap_gen
        {
            false
        } else {
            cell.set(LiveCounterDrainStamp {
                mm_id,
                resolved_gen,
                immediate_gen,
                remap_gen,
                last_sync: 0,
                last_insert_gen: 0,
                poll_stride: 0,
            });
            true
        }
    })
}

/// Returns `true` at most once per `(mm_id, insert_gen, remap_gen)` transition
/// when `CounterCache` has previously accepted hardware counter events
/// (`insert_gen != 0`) and now holds zero live events (e.g. after
/// `memory_unmapped_handler` invalidated them), so stranded invalidated
/// write-backs drain promptly without touching `resolved_counter_generation()`
/// on subsequent syncpoint increments.
#[inline]
fn should_drain_empty_counter_writebacks(mm_id: u64, insert_gen: u64, remap_gen: u64) -> bool {
    if insert_gen == 0 {
        return false;
    }
    std::thread_local! {
        static EMPTY_DRAIN_STAMPS: [std::cell::Cell<EmptyCounterDrainStamp>; EMPTY_COUNTER_DRAIN_SLOTS] = const {
            [
                std::cell::Cell::new(EmptyCounterDrainStamp::EMPTY),
                std::cell::Cell::new(EmptyCounterDrainStamp::EMPTY),
                std::cell::Cell::new(EmptyCounterDrainStamp::EMPTY),
                std::cell::Cell::new(EmptyCounterDrainStamp::EMPTY),
            ]
        };
    }
    let slot = (mm_id as usize) & (EMPTY_COUNTER_DRAIN_SLOTS - 1);
    EMPTY_DRAIN_STAMPS.with(|stamps| {
        let cell = &stamps[slot];
        let cur = cell.get();
        if cur.mm_id == mm_id && cur.insert_gen == insert_gen && cur.remap_gen == remap_gen {
            false
        } else {
            cell.set(EmptyCounterDrainStamp {
                mm_id,
                insert_gen,
                remap_gen,
            });
            true
        }
    })
}

/// Merges a sorted slice of physical addresses (each covering `span_size`
/// bytes) into contiguous/overlapping `(start_pa, merged_len)` runs inside
/// `out` without bridging gaps. Returns the number of merged runs written.
#[inline]
fn coalesce_sorted_pa_spans(sorted_pas: &[u64], span_size: u64, out: &mut [(u64, u64)]) -> usize {
    if sorted_pas.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let mut cur_start = sorted_pas[0];
    let mut cur_end = cur_start.saturating_add(span_size);
    for &pa in &sorted_pas[1..] {
        if pa <= cur_end {
            cur_end = cur_end.max(pa.saturating_add(span_size));
        } else {
            out[count] = (cur_start, cur_end - cur_start);
            count += 1;
            cur_start = pa;
            cur_end = pa.saturating_add(span_size);
        }
    }
    out[count] = (cur_start, cur_end - cur_start);
    count + 1
}

/// Drains resolved counter write-backs into guest memory and records coalesced
/// written ranges in `guest_writes`.
fn flush_counter_writebacks_to_journal(
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    resolved_gen: u64,
    immediate_gen: u64,
    drain_ns_out: Option<&mut u64>,
) {
    memory_manager.flush_counter_writebacks_if_changed_batch_timed(
        resolved_gen,
        immediate_gen,
        drain_ns_out,
        |written| {
            if !guest_writes.is_recording() || written.is_empty() {
                return;
            }
            const COUNTER_SIZE: u64 = size_of::<CounterData>() as u64;
            const STACK_CAP: usize = 64;
            if written.len() == 1 {
                let (gpu_va, pa) = written[0];
                if pa == PTE_UNMAPPED {
                    guest_writes.record_gpu_va(memory_manager, gpu_va, COUNTER_SIZE);
                } else {
                    guest_writes.record_physical_batch(&[(pa, COUNTER_SIZE)]);
                }
                return;
            }
            if written.len() <= STACK_CAP {
                let mut pas = [0u64; STACK_CAP];
                let mut pa_len = 0usize;
                for &(gpu_va, pa) in written {
                    if pa == PTE_UNMAPPED {
                        guest_writes.record_gpu_va(memory_manager, gpu_va, COUNTER_SIZE);
                    } else {
                        pas[pa_len] = pa;
                        pa_len += 1;
                    }
                }
                if pa_len == 0 {
                    return;
                }
                if pa_len == 1 {
                    guest_writes.record_physical_batch(&[(pas[0], COUNTER_SIZE)]);
                    return;
                }
                pas[..pa_len].sort_unstable();
                let mut merged = [(0u64, 0u64); STACK_CAP];
                let merged_len =
                    coalesce_sorted_pa_spans(&pas[..pa_len], COUNTER_SIZE, &mut merged);
                guest_writes.record_physical_batch(&merged[..merged_len]);
            } else {
                let mut pas = Vec::with_capacity(written.len());
                for &(gpu_va, pa) in written {
                    if pa == PTE_UNMAPPED {
                        guest_writes.record_gpu_va(memory_manager, gpu_va, COUNTER_SIZE);
                    } else {
                        pas.push(pa);
                    }
                }
                if pas.is_empty() {
                    return;
                }
                pas.sort_unstable();
                let mut merged = vec![(0u64, 0u64); pas.len()];
                let merged_len = coalesce_sorted_pa_spans(&pas, COUNTER_SIZE, &mut merged);
                guest_writes.record_physical_batch(&merged[..merged_len]);
            }
        },
    );
}

/// Increments a syncpoint after resolving the counters reported so far.
///
/// The guest may want an updated result once it sees the increment, so this
/// writes back all counters that have completed. Because `ThreadedRenderer` runs
/// both calls in FIFO order on the render thread, a counter resolved by
/// `update_counters` is observed by the write-back's `poll_result` in the same
/// pass.
pub fn increment_syncpoint<R: Renderer>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    syncpoint_id: u32,
) {
    increment_syncpoint_with_cache(context, memory_manager, guest_writes, syncpoint_id, None);
}

/// Like [`increment_syncpoint`], upgrading any resolved `Pending(ev)` entries
/// in `page_cache` to `Ready(val)` after draining counters so trailing handles
/// recycle cleanly.
pub(crate) fn increment_syncpoint_with_cache<R: Renderer>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    syncpoint_id: u32,
    page_cache: Option<&mut ReportPageCache>,
) {
    let diag = sem_diag::enabled();
    let t0 = diag.then(std::time::Instant::now);
    context.create_host_sync_if_needed(syncpoint_sync_flags_for_frame(context.frame_number()));
    let sync_ns = t0.map_or(0, |t| {
        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
    });
    let t1 = diag.then(std::time::Instant::now);
    let mut upd_ns = 0u64;
    let mut drain_ns = 0u64;
    let mut wr_ns = 0u64;
    let counter_cache = memory_manager.counter_cache();
    if counter_cache.has_live_events() {
        let mm_id = memory_manager.id();
        let remap_gen = memory_manager.remap_generation();
        let notifier = counter_cache.immediate_ready_notifier();
        let has_immediate_ready = !notifier.is_empty() || notifier.has_overflow();
        let pre_resolved = context.renderer().resolved_counter_generation();
        let pre_immediate = context.renderer().immediate_counter_generation();
        let cur_sync = context.renderer().get_current_sync();
        let insert_gen = counter_cache.event_insert_gen();
        if should_poll_live_counters(
            mm_id,
            pre_resolved,
            pre_immediate,
            remap_gen,
            cur_sync,
            insert_gen,
            has_immediate_ready,
        ) {
            context.renderer().update_counters();
            let resolved_gen = if pre_resolved == u64::MAX {
                u64::MAX
            } else {
                context.renderer().resolved_counter_generation()
            };
            let immediate_gen = if pre_immediate == u64::MAX {
                u64::MAX
            } else {
                context.renderer().immediate_counter_generation()
            };
            let t_after_upd = diag.then(std::time::Instant::now);
            if let (Some(ts), Some(te)) = (t1, t_after_upd) {
                upd_ns =
                    u64::try_from(te.saturating_duration_since(ts).as_nanos()).unwrap_or(u64::MAX);
            }
            let has_imm_now =
                has_immediate_ready || !notifier.is_empty() || notifier.has_overflow();
            if should_drain_live_counter_writebacks(
                mm_id,
                resolved_gen,
                immediate_gen,
                remap_gen,
                has_imm_now,
            ) {
                flush_counter_writebacks_to_journal(
                    memory_manager,
                    guest_writes,
                    resolved_gen,
                    immediate_gen,
                    diag.then_some(&mut drain_ns),
                );
                if let Some(ts) = t_after_upd {
                    let flush_ns = u64::try_from(ts.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    wr_ns = flush_ns.saturating_sub(drain_ns);
                }
            }
        }
    } else {
        let insert_gen = counter_cache.event_insert_gen();
        if insert_gen != 0
            && should_drain_empty_counter_writebacks(
                memory_manager.id(),
                insert_gen,
                memory_manager.remap_generation(),
            )
        {
            let t_flush = diag.then(std::time::Instant::now);
            flush_counter_writebacks_to_journal(
                memory_manager,
                guest_writes,
                u64::MAX,
                u64::MAX,
                diag.then_some(&mut drain_ns),
            );
            if let Some(ts) = t_flush {
                let flush_ns = u64::try_from(ts.elapsed().as_nanos()).unwrap_or(u64::MAX);
                wr_ns = flush_ns.saturating_sub(drain_ns);
            }
        }
    }
    if let Some(cache) = page_cache {
        cache.upgrade_resolved_cached_counters();
    }
    let t_inc = diag.then(std::time::Instant::now);
    guest_writes.increment_syncpoint(context.synchronization(), syncpoint_id);
    if let (Some(t_start), Some(t_i)) = (t1, t_inc) {
        let t_end = std::time::Instant::now();
        let inc_ns =
            u64::try_from(t_end.saturating_duration_since(t_i).as_nanos()).unwrap_or(u64::MAX);
        let cnt_ns =
            u64::try_from(t_end.saturating_duration_since(t_start).as_nanos()).unwrap_or(u64::MAX);
        sem_diag::record_syncpt(sync_ns, cnt_ns, upd_ns, drain_ns, wr_ns, inc_ns);
    }
}

/// Zero-draw counter bitmask flag for [`CounterType::SamplesPassed`].
pub(crate) const ZERO_DRAW_SAMPLES_PASSED: u8 = 1 << 0;
/// Zero-draw counter bitmask flag for [`CounterType::PrimitivesGenerated`].
pub(crate) const ZERO_DRAW_PRIMITIVES_GENERATED: u8 = 1 << 1;
/// Zero-draw counter bitmask flag for [`CounterType::TransformFeedbackPrimitivesWritten`].
pub(crate) const ZERO_DRAW_TRANSFORM_FEEDBACK: u8 = 1 << 2;
/// Counter-reuse bitmask flag for [`CounterType::SamplesPassed`] when zero
/// draws occurred since the previous hardware report of this kind.
pub(crate) const REUSE_COUNTER_SAMPLES_PASSED: u8 = 1 << 3;
/// Counter-reuse bitmask flag for [`CounterType::PrimitivesGenerated`] when
/// zero draws occurred since the previous hardware report of this kind.
pub(crate) const REUSE_COUNTER_PRIMITIVES_GENERATED: u8 = 1 << 4;
/// Counter-reuse bitmask flag for [`CounterType::TransformFeedbackPrimitivesWritten`]
/// when zero draws occurred since the previous hardware report of this kind.
pub(crate) const REUSE_COUNTER_TRANSFORM_FEEDBACK: u8 = 1 << 5;

/// Maps a Maxwell/Ampere `report_type` to its 3-slot hardware counter kind
/// index (`0 = SamplesPassed`, `1 = PrimitivesGenerated`,
/// `2 = TransformFeedbackPrimitivesWritten`).
#[inline]
#[allow(dead_code)]
pub(crate) const fn counter_kind_from_report_type(report_type: u32) -> Option<usize> {
    match report_type {
        0x15 => Some(0),
        0x12 => Some(1),
        0xb => Some(2),
        _ => None,
    }
}

/// Writes a GPU counter or semaphore to guest memory.
///
/// `semaphore_address` and `semaphore_payload` come from the 3D class state.
/// `render_target_scale` should come from `TextureManager` when available;
/// pass 1.0 as fallback.
pub fn report<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    argument: i32,
    semaphore_address: GpuVa,
    semaphore_payload: i32,
    render_target_scale: f32,
) {
    report_inner(
        context,
        memory_manager,
        guest_writes,
        None,
        argument,
        semaphore_address,
        semaphore_payload,
        render_target_scale,
        0,
    );
}

/// Like [`report`], using a channel-owned [`ReportPageCache`] instead of TLS.
#[inline]
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn report_with_cache<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    page_cache: &mut ReportPageCache,
    argument: i32,
    semaphore_address: GpuVa,
    semaphore_payload: i32,
    render_target_scale: f32,
) {
    report_inner(
        context,
        memory_manager,
        guest_writes,
        Some(page_cache),
        argument,
        semaphore_address,
        semaphore_payload,
        render_target_scale,
        0,
    );
}

/// Like [`report_with_cache`], short-circuiting hardware counter reports whose
/// bit in `zero_draw_mask` indicates zero draws since the last counter reset.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn report_with_cache_and_zero_draw<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    page_cache: &mut ReportPageCache,
    argument: i32,
    semaphore_address: GpuVa,
    semaphore_payload: i32,
    render_target_scale: f32,
    zero_draw_mask: u8,
) {
    report_inner(
        context,
        memory_manager,
        guest_writes,
        Some(page_cache),
        argument,
        semaphore_address,
        semaphore_payload,
        render_target_scale,
        zero_draw_mask,
    );
}

#[allow(clippy::too_many_arguments)]
fn report_inner<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    page_cache: Option<&mut ReportPageCache>,
    argument: i32,
    semaphore_address: GpuVa,
    semaphore_payload: i32,
    render_target_scale: f32,
    zero_draw_mask: u8,
) {
    let op = argument & 3;
    let report_type = ((argument >> 23) & 0x1f) as u32;
    // Bit 28: 0 = FourWords (16 bytes with timestamp), 1 = OneWord (4 bytes).
    let four_words = ((argument >> 28) & 1) == 0;

    match op {
        0 => {
            // Release
            release_semaphore(
                context,
                memory_manager,
                guest_writes,
                page_cache,
                semaphore_address,
                semaphore_payload,
                four_words,
            );
        }
        2 => {
            // Counter
            report_counter(
                context,
                memory_manager,
                guest_writes,
                page_cache,
                report_type,
                semaphore_address,
                semaphore_payload,
                render_target_scale,
                zero_draw_mask,
            );
        }
        3 => {
            // Reduction (bits 12..15 = op, bit 17 = unsigned format).
            let gpu_va = semaphore_address.pack();
            if memory_manager.is_mapped(gpu_va) {
                let red_op = (argument >> 12) & 0x7;
                let unsigned = ((argument >> 17) & 1) != 0;
                // SAFETY: `gpu_va` verified mapped above.
                let mem: i32 = unsafe { memory_manager.read_val(gpu_va, false) };
                let reduced = match red_op {
                    0 => mem.wrapping_add(semaphore_payload),
                    1 => {
                        if unsigned {
                            (mem as u32).min(semaphore_payload as u32) as i32
                        } else {
                            mem.min(semaphore_payload)
                        }
                    }
                    2 => {
                        if unsigned {
                            (mem as u32).max(semaphore_payload as u32) as i32
                        } else {
                            mem.max(semaphore_payload)
                        }
                    }
                    3 => {
                        if (mem as u32) < (semaphore_payload as u32) {
                            mem.wrapping_add(1)
                        } else {
                            0
                        }
                    }
                    4 => {
                        if (mem as u32) > 0 && (mem as u32) <= (semaphore_payload as u32) {
                            mem.wrapping_sub(1)
                        } else {
                            semaphore_payload
                        }
                    }
                    5 => mem & semaphore_payload,
                    6 => mem | semaphore_payload,
                    _ => mem ^ semaphore_payload,
                };
                release_semaphore(
                    context,
                    memory_manager,
                    guest_writes,
                    page_cache,
                    semaphore_address,
                    reduced,
                    four_words,
                );
            }
        }
        _ => {}
    }
}

/// Writes (releases) a GPU semaphore value (4-byte or 16-byte timestamp struct) to guest memory.
#[allow(clippy::too_many_arguments)]
fn release_semaphore<R: Renderer>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    page_cache: Option<&mut ReportPageCache>,
    semaphore_address: GpuVa,
    semaphore_payload: i32,
    four_words: bool,
) {
    let gpu_va = semaphore_address.pack();
    if let Some(syncpt_id) = try_decode_syncpt_shim(gpu_va) {
        increment_syncpoint_with_cache(
            context,
            memory_manager,
            guest_writes,
            syncpt_id,
            page_cache,
        );
        return;
    }
    let diag = sem_diag::enabled();
    let t0 = diag.then(std::time::Instant::now);
    if context.has_pending_sync() || context.has_buffer_migrations() {
        context.create_host_sync_if_needed(HostSyncFlags::NONE);
    }
    let sync_ns = t0.map_or(0, |t| {
        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
    });
    let t1 = diag.then(std::time::Instant::now);
    let page_pa = mark_report_page_cached(memory_manager, gpu_va, page_cache);
    let payload = u64::from(semaphore_payload as u32);
    if four_words {
        let data = CounterData {
            counter: payload,
            timestamp: context.get_timestamp(),
        };
        let data = data.to_le_bytes();
        write_semaphore_at_page(
            memory_manager,
            guest_writes,
            gpu_va,
            page_pa,
            &data,
            payload,
        );
    } else {
        let data = semaphore_payload.to_le_bytes();
        write_semaphore_at_page(
            memory_manager,
            guest_writes,
            gpu_va,
            page_pa,
            &data,
            payload,
        );
    }
    if let Some(t) = t1 {
        let write_ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
        sem_diag::record_release(sync_ns, write_ns, false);
    }
}

/// Executes an Ampere `NVC797_REPORT_SEMAPHORE_EXECUTE` (`0x0168`) or
/// `NVC7C0_REPORT_SEMAPHORE_EXECUTE` (`0x0168`) semaphore operation.
#[allow(clippy::too_many_arguments)]
pub fn report_ampere<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    execute_word: i32,
    gpu_va: u64,
    payload_lo: u32,
    payload_hi: u32,
    render_target_scale: f32,
    is_compute: bool,
) {
    report_ampere_inner(
        context,
        memory_manager,
        guest_writes,
        None,
        execute_word,
        gpu_va,
        payload_lo,
        payload_hi,
        render_target_scale,
        is_compute,
        0,
    );
}

/// Like [`report_ampere`], using a channel-owned [`ReportPageCache`] instead of TLS.
#[inline]
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn report_ampere_with_cache<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    page_cache: &mut ReportPageCache,
    execute_word: i32,
    gpu_va: u64,
    payload_lo: u32,
    payload_hi: u32,
    render_target_scale: f32,
    is_compute: bool,
) {
    report_ampere_inner(
        context,
        memory_manager,
        guest_writes,
        Some(page_cache),
        execute_word,
        gpu_va,
        payload_lo,
        payload_hi,
        render_target_scale,
        is_compute,
        0,
    );
}

/// Like [`report_ampere_with_cache`], short-circuiting hardware counter reports
/// whose bit in `zero_draw_mask` indicates zero draws since the last reset.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn report_ampere_with_cache_and_zero_draw<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    page_cache: &mut ReportPageCache,
    execute_word: i32,
    gpu_va: u64,
    payload_lo: u32,
    payload_hi: u32,
    render_target_scale: f32,
    is_compute: bool,
    zero_draw_mask: u8,
) {
    report_ampere_inner(
        context,
        memory_manager,
        guest_writes,
        Some(page_cache),
        execute_word,
        gpu_va,
        payload_lo,
        payload_hi,
        render_target_scale,
        is_compute,
        zero_draw_mask,
    );
}

#[allow(clippy::too_many_arguments)]
fn report_ampere_inner<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    page_cache: Option<&mut ReportPageCache>,
    execute_word: i32,
    gpu_va: u64,
    payload_lo: u32,
    payload_hi: u32,
    render_target_scale: f32,
    is_compute: bool,
    zero_draw_mask: u8,
) {
    let exec = execute_word as u32;
    let op = exec & 0x3;
    let (structure_size, reduction_en, red_op, red_signed, payload64_en, report_type) =
        if is_compute {
            (
                (exec >> 3) & 0x3,
                ((exec >> 6) & 1) != 0,
                (exec >> 7) & 0x7,
                ((exec >> 10) & 0x3) == 1,
                ((exec >> 12) & 1) != 0,
                0u32,
            )
        } else {
            (
                (exec >> 13) & 0x3,
                ((exec >> 20) & 1) != 0,
                (exec >> 21) & 0x7,
                ((exec >> 24) & 0x3) == 1,
                ((exec >> 27) & 1) != 0,
                (exec >> 7) & 0x1F,
            )
        };

    match op {
        // 0 = RELEASE
        0 => {
            if let Some(syncpt_id) = try_decode_syncpt_shim(gpu_va) {
                increment_syncpoint_with_cache(
                    context,
                    memory_manager,
                    guest_writes,
                    syncpt_id,
                    page_cache,
                );
                return;
            }
            let payload64 = (u64::from(payload_hi) << 32) | u64::from(payload_lo);
            if reduction_en {
                if memory_manager.is_mapped(gpu_va) {
                    if payload64_en {
                        // SAFETY: Verified mapped 64-bit address.
                        let mem: u64 = unsafe { memory_manager.read_val(gpu_va, false) };
                        let out = match red_op {
                            0 => mem.wrapping_add(payload64),
                            1 => {
                                if red_signed {
                                    (mem as i64).min(payload64 as i64) as u64
                                } else {
                                    mem.min(payload64)
                                }
                            }
                            2 => {
                                if red_signed {
                                    (mem as i64).max(payload64 as i64) as u64
                                } else {
                                    mem.max(payload64)
                                }
                            }
                            3 => {
                                if mem < payload64 {
                                    mem.wrapping_add(1)
                                } else {
                                    0
                                }
                            }
                            4 => {
                                if mem > 0 && mem <= payload64 {
                                    mem.wrapping_sub(1)
                                } else {
                                    payload64
                                }
                            }
                            5 => mem & payload64,
                            6 => mem | payload64,
                            _ => mem ^ payload64,
                        };
                        write_ampere_release(
                            context,
                            memory_manager,
                            guest_writes,
                            page_cache,
                            gpu_va,
                            out,
                            true,
                            structure_size,
                        );
                    } else {
                        // SAFETY: Verified mapped 32-bit address.
                        let mem: u32 = unsafe { memory_manager.read_val(gpu_va, false) };
                        let out = match red_op {
                            0 => mem.wrapping_add(payload_lo),
                            1 => {
                                if red_signed {
                                    (mem as i32).min(payload_lo as i32) as u32
                                } else {
                                    mem.min(payload_lo)
                                }
                            }
                            2 => {
                                if red_signed {
                                    (mem as i32).max(payload_lo as i32) as u32
                                } else {
                                    mem.max(payload_lo)
                                }
                            }
                            3 => {
                                if mem < payload_lo {
                                    mem.wrapping_add(1)
                                } else {
                                    0
                                }
                            }
                            4 => {
                                if mem > 0 && mem <= payload_lo {
                                    mem.wrapping_sub(1)
                                } else {
                                    payload_lo
                                }
                            }
                            5 => mem & payload_lo,
                            6 => mem | payload_lo,
                            _ => mem ^ payload_lo,
                        };
                        write_ampere_release(
                            context,
                            memory_manager,
                            guest_writes,
                            page_cache,
                            gpu_va,
                            u64::from(out),
                            false,
                            structure_size,
                        );
                    }
                }
            } else {
                write_ampere_release(
                    context,
                    memory_manager,
                    guest_writes,
                    page_cache,
                    gpu_va,
                    if payload64_en {
                        payload64
                    } else {
                        u64::from(payload_lo)
                    },
                    payload64_en,
                    structure_size,
                );
            }
        }
        // 2 = REPORT_ONLY
        2 => {
            if let Some(syncpt_id) = try_decode_syncpt_shim(gpu_va) {
                increment_syncpoint_with_cache(
                    context,
                    memory_manager,
                    guest_writes,
                    syncpt_id,
                    page_cache,
                );
                return;
            }
            if sem_diag::enabled() {
                sem_diag::record_ampere_counter();
            }
            let addr = GpuVa {
                high: (gpu_va >> 32) as u32,
                low: gpu_va as u32,
            };
            report_counter(
                context,
                memory_manager,
                guest_writes,
                page_cache,
                report_type,
                addr,
                payload_lo as i32,
                render_target_scale,
                zero_draw_mask,
            );
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn write_ampere_release<R: Renderer>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    page_cache: Option<&mut ReportPageCache>,
    gpu_va: u64,
    payload: u64,
    payload64: bool,
    structure_size: u32,
) {
    let diag = sem_diag::enabled();
    let t0 = diag.then(std::time::Instant::now);
    if context.has_pending_sync() || context.has_buffer_migrations() {
        context.create_host_sync_if_needed(HostSyncFlags::NONE);
    }
    let sync_ns = t0.map_or(0, |t| {
        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
    });
    let t1 = diag.then(std::time::Instant::now);
    let page_pa = mark_report_page_cached(memory_manager, gpu_va, page_cache);
    let write = |data: &[u8], payload: u64| {
        write_semaphore_at_page(memory_manager, guest_writes, gpu_va, page_pa, data, payload);
    };
    match structure_size {
        // 0 = FOUR_WORDS (16 bytes: payload + timestamp)
        0 => {
            let data = CounterData {
                counter: payload,
                timestamp: context.get_timestamp(),
            };
            write(&data.to_le_bytes(), payload);
        }
        // 2 = TWO_WORDS (8 bytes)
        2 => write(&payload.to_le_bytes(), payload),
        // 1 = ONE_WORD (4 bytes, or 8 bytes if payload64)
        _ => {
            if payload64 {
                write(&payload.to_le_bytes(), payload);
            } else {
                let payload = payload as u32;
                write(&payload.to_le_bytes(), u64::from(payload));
            }
        }
    }
    if let Some(t) = t1 {
        let write_ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
        sem_diag::record_release(sync_ns, write_ns, true);
    }
}

/// Writes a GPU counter to guest memory with a timestamp.
#[allow(clippy::too_many_arguments)]
fn report_counter<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    mut page_cache: Option<&mut ReportPageCache>,
    report_type: u32,
    semaphore_address: GpuVa,
    semaphore_payload: i32,
    render_target_scale: f32,
    zero_draw_mask: u8,
) {
    let diag = sem_diag::enabled();
    let t0 = diag.then(std::time::Instant::now);
    let gpu_va = semaphore_address.pack();
    let hw_kind = counter_kind_from_report_type(report_type);
    let zero_draw_hit = hw_kind.is_some_and(|k| match k {
        0 => (zero_draw_mask & ZERO_DRAW_SAMPLES_PASSED) != 0,
        1 => (zero_draw_mask & ZERO_DRAW_PRIMITIVES_GENERATED) != 0,
        2 => (zero_draw_mask & ZERO_DRAW_TRANSFORM_FEEDBACK) != 0,
        _ => false,
    });
    let reuse_allowed = !zero_draw_hit
        && hw_kind.is_some_and(|k| match k {
            0 => (zero_draw_mask & REUSE_COUNTER_SAMPLES_PASSED) != 0,
            1 => (zero_draw_mask & REUSE_COUNTER_PRIMITIVES_GENERATED) != 0,
            2 => (zero_draw_mask & REUSE_COUNTER_TRANSFORM_FEEDBACK) != 0,
            _ => false,
        });
    let hw_divisor = if report_type == 0x15 {
        render_target_scale * render_target_scale
    } else {
        1.0
    };
    let reused = if let Some(kind_idx) = hw_kind {
        if let Some(cache) = page_cache.as_deref_mut() {
            if zero_draw_hit || !reuse_allowed {
                cache.clear_cached_counter_kind(kind_idx);
                None
            } else {
                cache.try_reuse_counter(kind_idx, hw_divisor)
            }
        } else {
            None
        }
    } else {
        None
    };
    // Sample `remap_generation` BEFORE translating/caching `page_pa` so a
    // concurrent remap cannot pair a pre-remap `page_pa` with a newer `remap_gen`.
    let needs_register =
        !zero_draw_hit && hw_kind.is_some() && !matches!(reused, Some(ReusedCounter::Ready(_)));
    let remap_gen = if needs_register {
        memory_manager.remap_generation()
    } else {
        0
    };
    let page_pa = mark_report_page_cached(memory_manager, gpu_va, page_cache.as_deref_mut());
    let ticks = context.get_timestamp();

    // Zero-draw short-circuit (zero draws since `RESET_COUNTER`) or resolved
    // repeat-report reuse (`draws_since_last_report(kind_idx) == 0` with an
    // already-resolved cached event): bypass `BatchStream` / backend query
    // allocation and `CounterCache::register_with_writeback`, cancel any prior
    // pending event at `gpu_va`, and write `{val, ticks}` directly.
    if zero_draw_hit {
        memory_manager
            .counter_cache()
            .clear_event_if_present(gpu_va);
        write_counter_data(
            memory_manager,
            guest_writes,
            gpu_va,
            page_pa,
            CounterData {
                counter: 0,
                timestamp: ticks,
            },
        );
        if let Some(t) = t0 {
            sem_diag::record_counter_other(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        return;
    }
    if let Some(reused_counter) = reused {
        match reused_counter {
            ReusedCounter::Ready(direct_val) => {
                memory_manager
                    .counter_cache()
                    .clear_event_if_present(gpu_va);
                write_counter_data(
                    memory_manager,
                    guest_writes,
                    gpu_va,
                    page_pa,
                    CounterData {
                        counter: direct_val,
                        timestamp: ticks,
                    },
                );
            }
            ReusedCounter::Pending(shared_ev) => {
                let kind_idx = match hw_kind {
                    Some(0) => COUNTER_KIND_SAMPLES_PASSED,
                    Some(1) => COUNTER_KIND_PRIMITIVES_GENERATED,
                    Some(2) => COUNTER_KIND_TRANSFORM_FEEDBACK,
                    _ => unreachable!(),
                };
                register_counter(
                    memory_manager,
                    guest_writes,
                    gpu_va,
                    page_pa,
                    remap_gen,
                    ReportedCounter::Pending(shared_ev),
                    ticks,
                    kind_idx,
                    true,
                );
            }
        }
        if let Some(t) = t0 {
            sem_diag::record_counter_other(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        return;
    }

    match report_type {
        // Payload -- write immediately, zero-extending 32-bit payload so bit 31
        // does not sign-extend into the upper 32 bits. Clear any prior hardware
        // counter event at `gpu_va` (skips the mutex in one L1 atomic load via
        // `live_page_bloom` whenever `gpu_va`'s 4 KiB page holds no live events).
        0 => {
            memory_manager
                .counter_cache()
                .clear_event_if_present(gpu_va);
            let data = CounterData {
                counter: u64::from(semaphore_payload as u32),
                timestamp: ticks,
            };
            write_semaphore_at_page(
                memory_manager,
                guest_writes,
                gpu_va,
                page_pa,
                &data.to_le_bytes(),
                data.counter,
            );
            if let Some(t) = t0 {
                sem_diag::record_counter_payload(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        }
        // SamplesPassed
        0x15 => {
            let notifier = memory_manager.counter_cache().immediate_ready_notifier();
            let reported = context.renderer().report_counter_arc_with_notify(
                CounterType::SamplesPassed,
                hw_divisor,
                false,
                gpu_va,
                Some(notifier),
            );
            if let Some(cache) = page_cache {
                cache.record_reported_counter(0, hw_divisor, &reported);
            }
            register_counter(
                memory_manager,
                guest_writes,
                gpu_va,
                page_pa,
                remap_gen,
                reported,
                ticks,
                COUNTER_KIND_SAMPLES_PASSED,
                false,
            );
            if let Some(t) = t0 {
                sem_diag::record_counter_hw(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        }
        // PrimitivesGenerated
        0x12 => {
            let notifier = memory_manager.counter_cache().immediate_ready_notifier();
            let reported = context.renderer().report_counter_arc_with_notify(
                CounterType::PrimitivesGenerated,
                1.0,
                false,
                gpu_va,
                Some(notifier),
            );
            if let Some(cache) = page_cache {
                cache.record_reported_counter(1, 1.0, &reported);
            }
            register_counter(
                memory_manager,
                guest_writes,
                gpu_va,
                page_pa,
                remap_gen,
                reported,
                ticks,
                COUNTER_KIND_PRIMITIVES_GENERATED,
                false,
            );
            if let Some(t) = t0 {
                sem_diag::record_counter_hw(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        }
        // TransformFeedbackPrimitivesWritten
        0xb => {
            let notifier = memory_manager.counter_cache().immediate_ready_notifier();
            let reported = context.renderer().report_counter_arc_with_notify(
                CounterType::TransformFeedbackPrimitivesWritten,
                1.0,
                false,
                gpu_va,
                Some(notifier),
            );
            if let Some(cache) = page_cache {
                cache.record_reported_counter(2, 1.0, &reported);
            }
            register_counter(
                memory_manager,
                guest_writes,
                gpu_va,
                page_pa,
                remap_gen,
                reported,
                ticks,
                COUNTER_KIND_TRANSFORM_FEEDBACK,
                false,
            );
            if let Some(t) = t0 {
                sem_diag::record_counter_hw(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        }
        // All other Maxwell report types (ZcullStats, shader invocations, etc.):
        // clear any prior counter event and write a 0 counter + live GPU timestamp
        // so guest spin-waits never deadlock.
        _ => {
            memory_manager
                .counter_cache()
                .clear_event_if_present(gpu_va);
            let counter_data = CounterData {
                counter: 0,
                timestamp: ticks,
            };
            write_counter_data(memory_manager, guest_writes, gpu_va, page_pa, counter_data);
            if let Some(t) = t0 {
                sem_diag::record_counter_other(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
        }
    }
}

/// Registers a freshly reported GPU counter: when the event is already
/// resolved (`ReportedCounter::Ready`, e.g. synchronous/immediate backend),
/// writes `{val, ticks}` directly to guest memory with zero heap allocation or
/// deferred queue entry; otherwise stores the (potentially pooled)
/// `Arc<dyn CounterEvent>` in `CounterCache` (for conditional rendering + unmap
/// invalidation) and queues its pre-translated deferred write-back to `gpu_va`.
#[allow(clippy::too_many_arguments)]
fn register_counter(
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    gpu_va: u64,
    page_pa: u64,
    remap_gen: u64,
    reported: ReportedCounter,
    ticks: u64,
    kind_idx: u8,
    check_ready: bool,
) {
    let event = match reported {
        ReportedCounter::Ready(counter) => {
            if memory_manager.counter_cache().has_live_events() {
                memory_manager
                    .counter_cache()
                    .clear_event_if_present(gpu_va);
            }
            write_counter_data(
                memory_manager,
                guest_writes,
                gpu_va,
                page_pa,
                CounterData {
                    counter,
                    timestamp: ticks,
                },
            );
            return;
        }
        ReportedCounter::Pending(event) => event,
    };
    let page_off = gpu_va & 0xFFF;
    let pa = if page_pa != PTE_UNMAPPED && page_off <= 0xFF0 {
        page_pa + page_off
    } else {
        PTE_UNMAPPED
    };
    memory_manager.register_counter_with_writeback_kind(
        gpu_va,
        pa,
        remap_gen,
        event,
        ticks,
        check_ready,
        kind_idx,
    );
    note_polled_results();
}

/// Writes `CounterData` to GPU virtual address.
fn write_counter_data(
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    gpu_va: u64,
    page_pa: u64,
    data: CounterData,
) {
    write_report_at_page(
        memory_manager,
        guest_writes,
        gpu_va,
        page_pa,
        &data.to_le_bytes(),
    );
}

/// Writes `data`, which starts with `payload`, to GPU virtual address and records that in
/// `guest_writes` as the release of a semaphore, reusing pre-translated `page_pa` for
/// single-page writes to avoid redundant GPU page-table walks.
fn write_semaphore_at_page(
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    gpu_va: u64,
    page_pa: u64,
    data: &[u8],
    payload: u64,
) {
    let page_off = gpu_va & 0xFFF;
    let len = data.len() as u64;
    if page_pa != PTE_UNMAPPED && page_off + len <= 0x1000 {
        let pa = page_pa + page_off;
        memory_manager.physical().write_report_pa(pa, data);
        guest_writes.record_semaphore_release_pa(pa, len, payload);
    } else {
        memory_manager.write_tracked_resource(gpu_va, data);
        guest_writes.record_semaphore_release(memory_manager, gpu_va, len, payload);
    }
}

/// Writes `data` to GPU virtual address and records that in `guest_writes`, reusing
/// pre-translated `page_pa` for single-page writes.
fn write_report_at_page(
    memory_manager: &MemoryManager,
    guest_writes: &GuestWriteJournal,
    gpu_va: u64,
    page_pa: u64,
    data: &[u8],
) {
    let page_off = gpu_va & 0xFFF;
    let len = data.len() as u64;
    if page_pa != PTE_UNMAPPED && page_off + len <= 0x1000 {
        let pa = page_pa + page_off;
        memory_manager.physical().write_report_pa(pa, data);
        guest_writes.record(pa, len);
    } else {
        memory_manager.write_tracked_resource(gpu_va, data);
        guest_writes.record_gpu_va(memory_manager, gpu_va, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn counter_data_layout() {
        assert_eq!(std::mem::size_of::<CounterData>(), 16);
        assert_eq!(std::mem::align_of::<CounterData>(), 8);
    }

    #[test]
    fn reset_counter_type_values() {
        assert_eq!(ResetCounterType::SamplesPassed as u32, 1);
        assert_eq!(
            ResetCounterType::TransformFeedbackPrimitivesWritten as u32,
            0x10
        );
        assert_eq!(ResetCounterType::PrimitivesGenerated as u32, 0x1f);
    }

    #[test]
    fn report_counter_type_values() {
        assert_eq!(ReportCounterType::Payload as u32, 0);
        assert_eq!(ReportCounterType::SamplesPassed as u32, 0x15);
        assert_eq!(ReportCounterType::PrimitivesGenerated as u32, 0x12);
        assert_eq!(
            ReportCounterType::TransformFeedbackPrimitivesWritten as u32,
            0xb
        );
        assert_eq!(ReportCounterType::TessControlShaderInvocations as u32, 0x1b);
    }

    #[test]
    fn counter_data_default() {
        let cd = CounterData::default();
        assert_eq!(cd.counter, 0);
        assert_eq!(cd.timestamp, 0);
    }

    #[test]
    fn syncpoints_only_submit_early_for_polled_results() {
        // Not the shared instance, which other tests use at the same time.
        let results = PolledResults(AtomicBool::new(false));
        assert_eq!(results.take_syncpoint_flags(), HostSyncFlags::SYNCPOINT);

        results.note();
        results.note();
        let flags = results.take_syncpoint_flags();
        assert!(flags.contains(HostSyncFlags::STRICT_SYNCPOINT));
        assert!(flags.contains(HostSyncFlags::FORCE));
        assert_eq!(
            results.take_syncpoint_flags(),
            HostSyncFlags::SYNCPOINT,
            "submitted already",
        );
    }

    #[test]
    fn report_release_writes_payload_to_guest_memory() {
        use crate::engine::test_utils::MockRenderer;
        use crate::graphics_config::GraphicsConfig;
        use crate::memory::buffer::tests_support::make_test_deps;
        use crate::memory::memory_manager::PhysicalMemoryOps;
        use crate::memory::{BufferCache, PteKind};
        use crate::synchronization::SYNCPT_SHIM_BASE;
        use ryujinx_common::configuration::DirtyHacks;
        use std::sync::Mutex;

        // Flat byte-addressed physical memory backing for the test.
        struct TestMem(Mutex<Vec<u8>>);
        impl PhysicalMemoryOps for TestMem {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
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
                let mut m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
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

        let context = GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        );
        let mm = MemoryManager::new(Box::new(TestMem(Mutex::new(vec![0u8; 0x1_0000]))));

        // Map one page: GPU VA 0x1000 -> physical 0x2000.
        let va = 0x1000u64;
        mm.map(0x2000, va, 0x1000, PteKind::Pitch);

        // A 3D-class semaphore "Release" (control op == 0) writes `payload` to
        // `va` -- exactly the GPU completion fence a game spin-waits on during
        // init (the module-162 path). Verify the fence reaches guest memory.
        let payload = 0x1234_5678_i32;
        let address = GpuVa {
            high: u32::try_from(va >> 32).expect("high fits"),
            low: u32::try_from(va & 0xFFFF_FFFF).expect("low fits"),
        };
        let (renderer, phys, buffer_ctx) = make_test_deps(0x1000);
        let buffer_cache = BufferCache::new(renderer, phys, buffer_ctx);
        let journal = GuestWriteJournal::default();
        let searched = journal.prepare_bda_sync(&context, &buffer_cache);
        report(&context, &mm, &journal, 0, address, payload, 1.0);

        let stored = mm.get_span(va, 4, false);
        assert_eq!(
            i32::from_le_bytes(stored.try_into().expect("4 bytes")),
            payload,
            "3D-class semaphore Release writes the fence payload to guest memory",
        );

        // Neither that write nor a syncpoint increment is a reason to search all
        // buffers for guest writes again.
        let shim = GpuVa {
            high: (SYNCPT_SHIM_BASE >> 32) as u32,
            low: (SYNCPT_SHIM_BASE as u32) + 0x5000,
        };
        report(&context, &mm, &journal, 0, shim, 0, 1.0);
        assert_eq!(context.synchronization().get_syncpoint_value(5), 1);
        assert_eq!(
            context.sequence_number(),
            searched,
            "GPU->CPU release/syncpoint signals must not advance the sequence number",
        );
        assert_eq!(journal.prepare_bda_sync(&context, &buffer_cache), searched);
    }

    #[test]
    fn empty_counter_drain_gate_skips_idle_and_drains_on_unmap_transition() {
        use crate::engine::test_utils::MockRenderer;
        use crate::graphics_config::GraphicsConfig;
        use crate::memory::memory_manager::PhysicalMemoryOps;
        use crate::memory::{PteKind, UnmapEventArgs};
        use ryujinx_common::configuration::DirtyHacks;
        use ryujinx_graphics_gal::CounterEvent;
        use std::sync::{Arc, Mutex};

        struct TestMem(Mutex<Vec<u8>>);
        impl PhysicalMemoryOps for TestMem {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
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
                let mut m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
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

        struct TestCounterEvent {
            invalid: AtomicBool,
            ready: AtomicBool,
            value: AtomicU64,
        }

        impl TestCounterEvent {
            const fn new(value: u64) -> Self {
                Self {
                    invalid: AtomicBool::new(false),
                    ready: AtomicBool::new(false),
                    value: AtomicU64::new(value),
                }
            }
        }

        impl CounterEvent for TestCounterEvent {
            fn invalid(&self) -> bool {
                self.invalid.load(Ordering::Acquire)
            }
            fn set_invalid(&self, value: bool) {
                self.invalid.store(value, Ordering::Release);
            }
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                self.ready
                    .load(Ordering::Acquire)
                    .then(|| self.value.load(Ordering::Acquire))
            }
        }

        // Gate returns false when no HW counter was ever inserted (`insert_gen == 0`),
        // fires once per `(mm_id, insert_gen, remap_gen)` transition, and suppresses repeats.
        let mm_a = 0x5500_0001u64;
        let mm_b = 0x5500_0002u64;
        assert!(!should_drain_empty_counter_writebacks(mm_a, 0, 0));
        assert!(should_drain_empty_counter_writebacks(mm_a, 1, 0));
        assert!(!should_drain_empty_counter_writebacks(mm_a, 1, 0));
        assert!(should_drain_empty_counter_writebacks(mm_a, 1, 1));
        assert!(!should_drain_empty_counter_writebacks(mm_a, 1, 1));
        assert!(should_drain_empty_counter_writebacks(mm_a, 2, 1));
        assert!(!should_drain_empty_counter_writebacks(mm_a, 2, 1));
        // Distinct `mm_id` in another slot does not evict `mm_a`.
        assert!(should_drain_empty_counter_writebacks(mm_b, 1, 0));
        assert!(!should_drain_empty_counter_writebacks(mm_a, 2, 1));

        // End-to-end: unmapping a live counter clears `CounterCache` (`has_live_events() == false`)
        // while stranding an invalidated write-back in `MemoryManager`; `increment_syncpoint`
        // sweeps and drops the invalidated event on the next syncpoint.
        let context = GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        );
        let mm = MemoryManager::new(Box::new(TestMem(Mutex::new(vec![0u8; 0x1_0000]))));
        let journal = GuestWriteJournal::default();
        mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);

        let evt = Arc::new(TestCounterEvent::new(0xDEAD_BEEF));
        let dyn_evt: Arc<dyn CounterEvent> = Arc::clone(&evt) as Arc<dyn CounterEvent>;
        mm.counter_cache()
            .add_or_update(0x1000, Some(Arc::clone(&dyn_evt)));
        mm.queue_counter_writeback_with_pa(
            0x1000,
            0x2000,
            mm.remap_generation(),
            dyn_evt,
            99,
            false,
        );
        assert!(Arc::strong_count(&evt) > 1);

        // Resolving a live event writes `{value, ticks}` to guest memory on syncpoint increment.
        evt.ready.store(true, Ordering::Release);
        increment_syncpoint(&context, &mm, &journal, 1);
        assert!(!mm.counter_cache().has_live_events());
        assert_eq!(Arc::strong_count(&evt), 1);
        let written = mm.get_span(0x1000, 16, false);
        assert_eq!(
            u64::from_le_bytes(written[0..8].try_into().expect("8 bytes")),
            0xDEAD_BEEF
        );
        assert_eq!(
            u64::from_le_bytes(written[8..16].try_into().expect("8 bytes")),
            99
        );

        // Unmap clears `CounterCache` and marks an unresolved event invalid while bumping
        // `remap_generation`; `increment_syncpoint` sweeps and drops the stranded write-back.
        let evt_unmap = Arc::new(TestCounterEvent::new(0x1122_3344));
        let dyn_unmap: Arc<dyn CounterEvent> = Arc::clone(&evt_unmap) as Arc<dyn CounterEvent>;
        mm.counter_cache()
            .add_or_update(0x1000, Some(Arc::clone(&dyn_unmap)));
        mm.queue_counter_writeback_with_pa(
            0x1000,
            0x2000,
            mm.remap_generation(),
            dyn_unmap,
            88,
            false,
        );
        assert!(Arc::strong_count(&evt_unmap) > 1);

        mm.unmap(0x1000, 0x1000);
        mm.counter_cache()
            .memory_unmapped_handler(&UnmapEventArgs::new(0x1000, 0x1000));
        assert!(!mm.counter_cache().has_live_events());
        assert!(evt_unmap.invalid());

        increment_syncpoint(&context, &mm, &journal, 2);
        assert_eq!(
            Arc::strong_count(&evt_unmap),
            1,
            "stranded invalidated write-back must be dropped by empty-cache transition drain",
        );

        // Payload counter report clears and cancels a live pending counter at the same VA.
        mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);
        let evt2 = Arc::new(TestCounterEvent::new(0xCAFE_BABE));
        let dyn_evt2: Arc<dyn CounterEvent> = Arc::clone(&evt2) as Arc<dyn CounterEvent>;
        mm.counter_cache()
            .add_or_update(0x1000, Some(Arc::clone(&dyn_evt2)));
        mm.queue_counter_writeback_with_pa(
            0x1000,
            0x2000,
            mm.remap_generation(),
            dyn_evt2,
            77,
            false,
        );
        assert!(Arc::strong_count(&evt2) > 1);

        let gpu_va = GpuVa {
            high: 0,
            low: 0x1000,
        };
        report(&context, &mm, &journal, 2, gpu_va, 0x1234, 1.0);
        assert!(!mm.counter_cache().has_live_events());
        assert_eq!(
            Arc::strong_count(&evt2),
            1,
            "payload counter report must cancel live write-back immediately",
        );
    }

    #[test]
    fn coalesce_counter_pa_spans_merges_contiguous_without_bridging_gaps() {
        let mut out = [(0u64, 0u64); 8];

        // Empty slice.
        assert_eq!(coalesce_sorted_pa_spans(&[], 16, &mut out), 0);

        // Single entry.
        assert_eq!(coalesce_sorted_pa_spans(&[0x2000], 16, &mut out), 1);
        assert_eq!(out[0], (0x2000, 16));

        // Contiguous 16-byte spans coalesce into one 48-byte span.
        let mut contiguous = [0x2020u64, 0x2000, 0x2010];
        contiguous.sort_unstable();
        let n = coalesce_sorted_pa_spans(&contiguous, 16, &mut out);
        assert_eq!(&out[..n], [(0x2000, 48)]);

        // Duplicate and overlapping spans coalesce without inflating length.
        let mut overlap = [0x2000u64, 0x2000, 0x2008];
        overlap.sort_unstable();
        let n = coalesce_sorted_pa_spans(&overlap, 16, &mut out);
        assert_eq!(&out[..n], [(0x2000, 24)]);

        // Gaps are never bridged.
        let mut gapped = [0x3000u64, 0x2010, 0x2050, 0x2000];
        gapped.sort_unstable();
        let n = coalesce_sorted_pa_spans(&gapped, 16, &mut out);
        assert_eq!(&out[..n], [(0x2000, 32), (0x2050, 16), (0x3000, 16)]);
    }

    #[test]
    fn live_counter_drain_cache_skips_when_gens_unchanged_and_drains_on_advance() {
        let mm_a = 0x7700_0001u64;
        let mm_b = 0x7700_0002u64;

        // First observation drains; identical tuple skips in O(1).
        assert!(should_drain_live_counter_writebacks(mm_a, 10, 2, 5, false));
        assert!(!should_drain_live_counter_writebacks(mm_a, 10, 2, 5, false));

        // Advancing any of `(resolved_gen, immediate_gen, remap_gen)` triggers drain once.
        assert!(should_drain_live_counter_writebacks(mm_a, 11, 2, 5, false));
        assert!(!should_drain_live_counter_writebacks(mm_a, 11, 2, 5, false));
        assert!(should_drain_live_counter_writebacks(mm_a, 11, 3, 5, false));
        assert!(!should_drain_live_counter_writebacks(mm_a, 11, 3, 5, false));
        assert!(should_drain_live_counter_writebacks(mm_a, 11, 3, 6, false));
        assert!(!should_drain_live_counter_writebacks(mm_a, 11, 3, 6, false));

        // Non-empty `immediate_ready` always drains, then skips once drained.
        assert!(should_drain_live_counter_writebacks(mm_a, 11, 3, 6, true));
        assert!(!should_drain_live_counter_writebacks(mm_a, 11, 3, 6, false));

        // Distinct `mm_id` in another slot does not evict `mm_a`.
        assert!(should_drain_live_counter_writebacks(mm_b, 1, 1, 1, false));
        assert!(!should_drain_live_counter_writebacks(mm_a, 11, 3, 6, false));

        // `u64::MAX` (non-generation backends) always drains.
        assert!(should_drain_live_counter_writebacks(
            mm_a,
            u64::MAX,
            3,
            6,
            false,
        ));
        assert!(should_drain_live_counter_writebacks(
            mm_a,
            11,
            u64::MAX,
            6,
            false,
        ));
    }

    #[test]
    fn live_counter_poll_cache_skips_unchanged_gens_until_backstop() {
        let mm_id = 0x8800_0001u64;

        // First observation polls; identical state skips.
        assert!(should_poll_live_counters(mm_id, 10, 2, 5, 100, 1, false));
        assert!(!should_poll_live_counters(mm_id, 10, 2, 5, 100, 1, false));

        // Advancing `cur_sync` or `insert_gen` triggers an immediate poll once.
        assert!(should_poll_live_counters(mm_id, 10, 2, 5, 101, 1, false));
        assert!(!should_poll_live_counters(mm_id, 10, 2, 5, 101, 1, false));
        assert!(should_poll_live_counters(mm_id, 10, 2, 5, 101, 2, false));
        assert!(!should_poll_live_counters(mm_id, 10, 2, 5, 101, 2, false));

        // `has_immediate_ready` always polls.
        assert!(should_poll_live_counters(mm_id, 10, 2, 5, 101, 2, true));

        // Periodic backstop polls once after 63 consecutive skipped checks.
        let mut polled = false;
        for _ in 0..64 {
            if should_poll_live_counters(mm_id, 10, 2, 5, 101, 2, false) {
                polled = true;
                break;
            }
        }
        assert!(polled, "periodic backstop must eventually poll");

        // `u64::MAX` gens always poll.
        assert!(should_poll_live_counters(
            mm_id,
            u64::MAX,
            2,
            5,
            101,
            2,
            false,
        ));
    }

    #[test]
    fn zero_draw_counter_report_short_circuits_and_clears_prior_event() {
        use crate::engine::test_utils::MockRenderer;
        use crate::graphics_config::GraphicsConfig;
        use crate::memory::PteKind;
        use crate::memory::memory_manager::PhysicalMemoryOps;
        use ryujinx_common::configuration::DirtyHacks;
        use ryujinx_graphics_gal::CounterEvent;
        use std::sync::{Arc, Mutex};

        struct TestMem(Mutex<Vec<u8>>);
        impl PhysicalMemoryOps for TestMem {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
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
                let mut m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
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

        struct PendingEvent(AtomicBool);
        impl CounterEvent for PendingEvent {
            fn invalid(&self) -> bool {
                self.0.load(Ordering::Acquire)
            }
            fn set_invalid(&self, value: bool) {
                self.0.store(value, Ordering::Release);
            }
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                None
            }
        }

        let context = GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        );
        let mm = MemoryManager::new(Box::new(TestMem(Mutex::new(vec![0xFFu8; 0x1_0000]))));
        let journal = GuestWriteJournal::default();
        let mut page_cache = ReportPageCache::new();
        let va = 0x1000u64;
        mm.map(0x2000, va, 0x1000, PteKind::Pitch);

        // Seed a live pending counter event at `va`.
        let prior = Arc::new(PendingEvent(AtomicBool::new(false)));
        let dyn_prior: Arc<dyn CounterEvent> = Arc::clone(&prior) as Arc<dyn CounterEvent>;
        mm.counter_cache()
            .add_or_update(va, Some(Arc::clone(&dyn_prior)));
        mm.queue_counter_writeback_with_pa(va, 0x2000, mm.remap_generation(), dyn_prior, 42, false);
        assert!(mm.counter_cache().has_live_events());

        // Maxwell `SamplesPassed` (`report_type = 0x15`, `op = 2`) with
        // `ZERO_DRAW_SAMPLES_PASSED` must bypass `CounterCache`, cancel the
        // prior live event, and write `{0, ticks}` directly.
        let maxwell_arg = 2i32 | (0x15i32 << 23);
        let addr = GpuVa {
            high: 0,
            low: va as u32,
        };
        report_with_cache_and_zero_draw(
            &context,
            &mm,
            &journal,
            &mut page_cache,
            maxwell_arg,
            addr,
            0,
            1.0,
            ZERO_DRAW_SAMPLES_PASSED,
        );
        assert!(
            !mm.counter_cache().has_live_events(),
            "zero-draw short-circuit must cancel prior event and register none"
        );
        assert!(prior.invalid());
        let raw = mm.get_span(va, 16, false);
        assert_eq!(
            u64::from_le_bytes(raw[0..8].try_into().expect("8 bytes")),
            0
        );
        let ts = u64::from_le_bytes(raw[8..16].try_into().expect("8 bytes"));
        assert_ne!(ts, u64::MAX, "live GPU timestamp must be written");

        // Ampere `PrimitivesGenerated` (`report_type = 0x12`, `op = 2`) with
        // `ZERO_DRAW_PRIMITIVES_GENERATED` writes `{0, ticks}` directly too.
        let va2 = 0x1020u64;
        let ampere_exec = 2i32 | (0x12i32 << 7);
        report_ampere_with_cache_and_zero_draw(
            &context,
            &mm,
            &journal,
            &mut page_cache,
            ampere_exec,
            va2,
            0,
            0,
            1.0,
            false,
            ZERO_DRAW_PRIMITIVES_GENERATED,
        );
        assert!(!mm.counter_cache().has_live_events());
        let raw2 = mm.get_span(va2, 16, false);
        assert_eq!(
            u64::from_le_bytes(raw2[0..8].try_into().expect("8 bytes")),
            0
        );
    }

    #[test]
    fn polled_counter_is_always_immediate_while_polled_bda_paces_and_escalates() {
        let counter = PolledResults(AtomicBool::new(false));
        let bda = PolledBda::new();

        // Idle: returns plain SYNCPOINT.
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 10, 1_000_000, false),
            HostSyncFlags::SYNCPOINT
        );

        // First BDA note on frame 10 escalates immediately (uninitialized last_strict_frame).
        bda.note(10);
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 10, 10_000_000, false),
            HostSyncFlags::STRICT_SYNCPOINT | HostSyncFlags::FORCE
        );

        // Subsequent BDA writes on the SAME frame within `< 2 ms` (no stall) pace to SYNCPOINT
        // without FORCE, while keeping `bda.pending == true`.
        bda.note(10);
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 10, 10_500_000, false),
            HostSyncFlags::SYNCPOINT
        );
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 10, 11_999_999, false),
            HostSyncFlags::SYNCPOINT
        );

        // Once `>= 2 ms` has elapsed, the latched pending BDA write escalates automatically.
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 10, 12_000_000, false),
            HostSyncFlags::STRICT_SYNCPOINT | HostSyncFlags::FORCE
        );
        // After escalation, no pending BDA remains.
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 10, 15_000_000, false),
            HostSyncFlags::SYNCPOINT
        );

        // Frame change escalates immediately even 10 us after the previous strict BDA submit.
        bda.note(10);
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 10, 12_010_000, false),
            HostSyncFlags::SYNCPOINT
        );
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 11, 12_020_000, false),
            HostSyncFlags::STRICT_SYNCPOINT | HostSyncFlags::FORCE
        );

        // Active compute readback stall tightens pacing from 2 ms to 250 us.
        bda.note(11);
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 11, 12_120_000, true),
            HostSyncFlags::SYNCPOINT
        );
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 11, 12_270_000, true),
            HostSyncFlags::STRICT_SYNCPOINT | HostSyncFlags::FORCE
        );

        // Real hardware counter (`POLLED_COUNTER`) ALWAYS escalates immediately,
        // even 10 us after a strict submit on the same frame, and retires pending BDA too.
        bda.note(11);
        counter.note();
        assert_eq!(
            take_polled_syncpoint_flags(&counter, &bda, 11, 12_280_000, false),
            HostSyncFlags::STRICT_SYNCPOINT | HostSyncFlags::FORCE
        );
        assert!(!bda.pending.load(Ordering::Acquire));
    }

    #[test]
    fn reuse_counter_writes_cached_resolved_value_with_zero_counter_cache_traffic() {
        use crate::engine::test_utils::MockRenderer;
        use crate::graphics_config::GraphicsConfig;
        use crate::memory::PteKind;
        use crate::memory::memory_manager::PhysicalMemoryOps;
        use ryujinx_common::configuration::DirtyHacks;
        use std::sync::Mutex;

        struct TestMem(Mutex<Vec<u8>>);
        impl PhysicalMemoryOps for TestMem {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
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
                let mut m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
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

        struct ResolvableEvent(AtomicU64, AtomicBool);
        impl CounterEvent for ResolvableEvent {
            fn invalid(&self) -> bool {
                self.1.load(Ordering::Acquire)
            }
            fn set_invalid(&self, value: bool) {
                self.1.store(value, Ordering::Release);
            }
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                Some(self.0.load(Ordering::Acquire))
            }
        }

        let context = GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        );
        let mm = MemoryManager::new(Box::new(TestMem(Mutex::new(vec![0u8; 0x1_0000]))));
        let journal = GuestWriteJournal::default();
        let mut page_cache = ReportPageCache::new();
        let va = 0x1000u64;
        mm.map(0x2000, va, 0x1000, PteKind::Pitch);

        // Seed `last_reported_event[0]` (SamplesPassed, scale 1.0) with a resolved event = 4242.
        let ev: Arc<dyn CounterEvent> = Arc::new(ResolvableEvent(
            AtomicU64::new(4242),
            AtomicBool::new(false),
        ));
        page_cache.record_reported_counter(0, 1.0, &ReportedCounter::Pending(ev));

        // Repeat `SamplesPassed` report with `REUSE_COUNTER_SAMPLES_PASSED`:
        // writes `{4242, ticks}` directly with ZERO `CounterCache` registration!
        let maxwell_arg = 2i32 | (0x15i32 << 23);
        let addr = GpuVa {
            high: 0,
            low: va as u32,
        };
        report_with_cache_and_zero_draw(
            &context,
            &mm,
            &journal,
            &mut page_cache,
            maxwell_arg,
            addr,
            0,
            1.0,
            REUSE_COUNTER_SAMPLES_PASSED,
        );
        assert!(!mm.counter_cache().has_live_events());
        let raw = mm.get_span(va, 16, false);
        assert_eq!(
            u64::from_le_bytes(raw[0..8].try_into().expect("8 bytes")),
            4242
        );

        // Once upgraded to `Ready(4242)`, a second repeat report reuses it too.
        let va2 = 0x1020u64;
        let ampere_exec = 2i32 | (0x15i32 << 7);
        report_ampere_with_cache_and_zero_draw(
            &context,
            &mm,
            &journal,
            &mut page_cache,
            ampere_exec,
            va2,
            0,
            0,
            1.0,
            false,
            REUSE_COUNTER_SAMPLES_PASSED,
        );
        assert!(!mm.counter_cache().has_live_events());
        let raw2 = mm.get_span(va2, 16, false);
        assert_eq!(
            u64::from_le_bytes(raw2[0..8].try_into().expect("8 bytes")),
            4242
        );

        // Calling with `reuse_allowed == false` (after a draw) clears the cached entry.
        page_cache.clear_all_cached_counters();
        assert!(page_cache.try_reuse_counter(0, 1.0).is_none());
    }

    #[test]
    fn reuse_counter_pending_shares_inflight_event_and_syncpoint_upgrades_cached_report() {
        use crate::engine::test_utils::MockRenderer;
        use crate::graphics_config::GraphicsConfig;
        use crate::memory::PteKind;
        use crate::memory::memory_manager::PhysicalMemoryOps;
        use ryujinx_common::configuration::DirtyHacks;
        use std::sync::Mutex;
        use std::sync::atomic::AtomicUsize;

        struct TestMem(Mutex<Vec<u8>>);
        impl PhysicalMemoryOps for TestMem {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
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
                let mut m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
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

        struct SharedSlot {
            ready: AtomicBool,
            value: AtomicU64,
            shares: AtomicUsize,
            recycled: AtomicUsize,
        }

        struct ShareablePendingEvent {
            slot: Arc<SharedSlot>,
            invalid: AtomicBool,
        }

        impl ShareablePendingEvent {
            fn new(slot: Arc<SharedSlot>) -> Arc<Self> {
                Arc::new(Self {
                    slot,
                    invalid: AtomicBool::new(false),
                })
            }
        }

        impl CounterEvent for ShareablePendingEvent {
            fn invalid(&self) -> bool {
                self.invalid.load(Ordering::Acquire)
            }
            fn set_invalid(&self, value: bool) {
                self.invalid.store(value, Ordering::Release);
            }
            fn reserve_for_host_access(&self) -> bool {
                false
            }
            fn flush(&self) {}
            fn poll_result(&self) -> Option<u64> {
                self.slot
                    .ready
                    .load(Ordering::Acquire)
                    .then(|| self.slot.value.load(Ordering::Acquire))
            }
            fn share_pending(&self) -> Option<Arc<dyn CounterEvent>> {
                self.slot.shares.fetch_add(1, Ordering::Relaxed);
                Some(Self::new(Arc::clone(&self.slot)))
            }
            fn recycle(self: Arc<Self>) {
                self.slot.recycled.fetch_add(1, Ordering::Relaxed);
            }
        }

        let context = GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        );
        let mm = MemoryManager::new(Box::new(TestMem(Mutex::new(vec![0u8; 0x1_0000]))));
        let journal = GuestWriteJournal::default();
        let mut page_cache = ReportPageCache::new();
        let va_shared = 0x1000u64;
        let va_after_upgrade = 0x1020u64;
        mm.map(0x2000, va_shared, 0x1000, PteKind::Pitch);

        let shared_slot = Arc::new(SharedSlot {
            ready: AtomicBool::new(false),
            value: AtomicU64::new(0),
            shares: AtomicUsize::new(0),
            recycled: AtomicUsize::new(0),
        });
        let orig_ev = ShareablePendingEvent::new(Arc::clone(&shared_slot));
        page_cache.record_reported_counter(
            0,
            1.0,
            &ReportedCounter::Pending(Arc::clone(&orig_ev) as _),
        );

        // Unresolved repeat report with `REUSE_COUNTER_SAMPLES_PASSED` shares
        // `orig_ev` via `share_pending()` and registers it in `CounterCache`
        // without creating a new backend counter report.
        let maxwell_arg = 2i32 | (0x15i32 << 23);
        let addr = GpuVa {
            high: 0,
            low: va_shared as u32,
        };
        report_with_cache_and_zero_draw(
            &context,
            &mm,
            &journal,
            &mut page_cache,
            maxwell_arg,
            addr,
            0,
            1.0,
            REUSE_COUNTER_SAMPLES_PASSED,
        );
        assert_eq!(shared_slot.shares.load(Ordering::Relaxed), 1);
        assert!(mm.counter_cache().has_live_events());
        assert!(mm.counter_cache().contains(va_shared));

        // Resolving the shared slot and calling `increment_syncpoint_with_cache`
        // writes `{9876, ticks}` to guest RAM AND upgrades `last_reported_event[0]`
        // from `Pending(orig_ev)` to `Ready(9876)`, recycling the cached handle.
        shared_slot.value.store(9876, Ordering::Release);
        shared_slot.ready.store(true, Ordering::Release);
        increment_syncpoint_with_cache(&context, &mm, &journal, 1, Some(&mut page_cache));
        assert!(!mm.counter_cache().has_live_events());
        let raw = mm.get_span(va_shared, 16, false);
        assert_eq!(
            u64::from_le_bytes(raw[0..8].try_into().expect("8 bytes")),
            9876
        );
        assert!(matches!(
            page_cache.try_reuse_counter(0, 1.0),
            Some(ReusedCounter::Ready(9876))
        ));
        // Both the drained shared handle and the upgraded cached handle were recycled.
        assert_eq!(shared_slot.recycled.load(Ordering::Relaxed), 2);
        assert_eq!(Arc::strong_count(&orig_ev), 1);

        // Subsequent repeat report hits `ReusedCounter::Ready(9876)` directly
        // with zero additional `share_pending()` calls and zero `CounterCache` traffic.
        let addr2 = GpuVa {
            high: 0,
            low: va_after_upgrade as u32,
        };
        report_with_cache_and_zero_draw(
            &context,
            &mm,
            &journal,
            &mut page_cache,
            maxwell_arg,
            addr2,
            0,
            1.0,
            REUSE_COUNTER_SAMPLES_PASSED,
        );
        assert_eq!(shared_slot.shares.load(Ordering::Relaxed), 1);
        assert!(!mm.counter_cache().has_live_events());
        let raw2 = mm.get_span(va_after_upgrade, 16, false);
        assert_eq!(
            u64::from_le_bytes(raw2[0..8].try_into().expect("8 bytes")),
            9876
        );
    }
}
