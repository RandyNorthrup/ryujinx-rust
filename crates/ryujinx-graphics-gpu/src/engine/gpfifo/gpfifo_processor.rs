// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU General Purpose FIFO command processor.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.GPFifo.GPFifoProcessor`.
//!
//! Parses GPU push buffer command streams, maintaining a DMA state machine
//! that tracks incrementing/non-incrementing method writes and dispatches
//! to engine subchannels via the `ProcessorContext` trait.

use std::time::{Duration, Instant};

use ryujinx_graphics_gal::Capabilities;

use crate::engine::gpfifo::gpfifo_class::{
    FifoRegisterAction, GPFifoClass, SemaphoreAcquireMode, SyncpointbAction,
};
use crate::engine::gpfifo::gpfifo_device::{
    FifoEntryFeed, YieldReason, blocked_acquire_ready, report_yield,
};
use crate::engine::gpfifo::{CompressedMethod, SecOp};
use crate::engine::guest_write_journal::SubmissionSerial;
use crate::engine::mme::{MacroHleFunctionName, MacroStartResult};
use crate::engine::threed::semaphore_updater::syncpoint_sync_flags;
use crate::engine::threed::threed_class_state::ThreedClassState;
use crate::memory::MemoryManager;
use crate::synchronization::{HostSyncFlags, SynchronizationManager};

/// Macro slot count and bitmask.
const MACROS_COUNT: usize = 0x80;
/// Mask for macro index extraction.
const MACRO_INDEX_MASK: i32 = (MACROS_COUNT as i32) - 1;

/// First method of the engine register range.
const ENGINE_METHOD_START: i32 = 0x60;
/// First method of the macro range.
const MACRO_METHOD_START: i32 = 0xe00;

/// Method that releases a semaphore or reports a counter on the 3D class.
const REPORT_SEMAPHORE_METHOD: i32 =
    (std::mem::offset_of!(ThreedClassState, semaphore_control) / 4) as i32;
/// First Ampere 3D/Compute report-semaphore method (`0x0158 / 4`).
const AMPERE_REPORT_SEMAPHORE_START: i32 = 0x56;
/// Ampere 3D/Compute report-semaphore execute method (`0x0168 / 4`).
const AMPERE_REPORT_SEMAPHORE_EXECUTE_METHOD: i32 = 0x5a;

/// Method offset for inline-to-memory data loading.
const LOAD_INLINE_DATA_METHOD_OFFSET: i32 = 0x6d;
/// Method offset for uniform buffer update data (3D class, 16 alias words `0x8e4..0x8f4`).
const UNIFORM_BUFFER_UPDATE_DATA_METHOD_OFFSET: i32 = 0x8e4;
/// Exclusive end method offset for uniform buffer update data aliases.
const UNIFORM_BUFFER_UPDATE_DATA_METHOD_END: i32 = 0x8f4;

/// Byte offsets of the semaphore registers of the FIFO class.
mod semaphore_regs {
    use std::mem::offset_of;

    use crate::engine::gpfifo::gpfifo_class_state::GpFifoClassState;

    pub const SEMAPHOREA: i32 = offset_of!(GpFifoClassState, semaphore_a) as i32;
    pub const SEMAPHOREB: i32 = offset_of!(GpFifoClassState, semaphore_b) as i32;
    pub const SEMAPHOREC: i32 = offset_of!(GpFifoClassState, semaphore_c) as i32;
    /// Executes the operation.
    pub const SEMAPHORED: i32 = offset_of!(GpFifoClassState, semaphore_d) as i32;

    // Same for Ampere (`NVC76F_SEM_*`).
    pub const SEM_ADDR_LO: i32 = offset_of!(GpFifoClassState, reserved_5c) as i32;
    pub const SEM_ADDR_HI: i32 = offset_of!(GpFifoClassState, reserved_60) as i32;
    pub const SEM_PAYLOAD_LO: i32 = offset_of!(GpFifoClassState, reserved_64) as i32;
    pub const SEM_PAYLOAD_HI: i32 = offset_of!(GpFifoClassState, reserved_68) as i32;
    /// Executes the operation.
    pub const SEM_EXECUTE: i32 = offset_of!(GpFifoClassState, reserved_6c) as i32;
}

/// Longest time to wait for a syncpoint. It never being reached would otherwise
/// block the channel forever (same limit as
/// [`SynchronizationManager::wait_on_syncpoint`]).
const SYNCPOINT_WAIT_TIMEOUT: Duration = Duration::from_secs(1);

/// How far [`ProcessorContext::write_subchannel0_packets`] got.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PacketBurst {
    /// Number of words that were consumed.
    pub consumed: usize,
    /// Whether it stopped behind a packet that released a semaphore, because a blocked
    /// channel could go on now.
    pub released: bool,
}

/// How far [`ProcessorContext::write_subchannel0_packets_with_feed`] got
/// across one or more consecutive pushbuffer entries.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MultiEntryBurst {
    /// Absolute word offset reached inside the active entry of `feed` when
    /// the burst stopped.
    pub consumed: usize,
    /// Whether it stopped behind a packet that released a semaphore while a
    /// blocked channel could proceed.
    pub released: bool,
    /// Number of entry boundaries crossed directly inside the burst.
    pub advanced_entries: usize,
}

/// Zero-overhead `RYUJINX_DIAG_STATS=1` breakdown of subchannel-0 burst breaks,
/// non-inline HLE macros, and `sub0` vs outer `GPFifoProcessor` dispatch time.
pub(crate) mod sub0_diag {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::MacroHleFunctionName;

    /// Break reason: reached the end of the current command-buffer slice.
    pub const REASON_END_OF_CB: usize = 0;
    /// Break reason: encountered a packet targeting subchannel != 0.
    pub const REASON_NON_SUB0: usize = 1;
    /// Break reason: method address below `ENGINE_METHOD_START` (FIFO class, WFI, semaphore, shadow RAM, macro RAM).
    pub const REASON_LT_ENGINE: usize = 2;
    /// Break reason: odd macro method address (multi-packet macro arguments).
    pub const REASON_ODD_MACRO: usize = 3;
    /// Break reason: subchannel-0 macro not eligible for inline execution (cold slot, non-inline HLE, or fallback).
    pub const REASON_NON_INLINE_MACRO: usize = 4;
    /// Break reason: packet or macro arguments span past the end of the current GPFIFO entry.
    pub const REASON_INCOMPLETE_PKT: usize = 5;
    /// Break reason: `CLASS_NEEDS_DEPS` register (`LOAD_INLINE_DATA` or `SYNCPOINT_ACTION`).
    pub const REASON_NEEDS_DEPS: usize = 6;
    /// Break reason: macro encountered while deferred draws or `flush_skips` were active.
    pub const REASON_DEFERRED_OR_SKIP: usize = 7;
    /// Break reason: yielded after semaphore release or non-HLE macro while a channel is blocked.
    pub const REASON_SEM_YIELD: usize = 8;
    /// Break reason: other boundary (unsupported `SecOp`, register span overflow, `full()` unavailable).
    pub const REASON_OTHER: usize = 9;

    /// `incomplete_pkt` sub-reason: no `FifoEntryFeed` attached (single-entry burst).
    pub const INCOMP_NO_FEED: usize = 0;
    /// `incomplete_pkt` sub-reason: split HLE macro had unsupported `SecOp` / count.
    pub const INCOMP_NON_ONEINC: usize = 1;
    /// `incomplete_pkt` sub-reason: split HLE macro had partial args exceeding stack stitch cap.
    pub const INCOMP_WRONG_LEN: usize = 2;
    /// `incomplete_pkt` sub-reason: split HLE macro required `SkipFlush(> 1)` (multi-entry indirect count).
    pub const INCOMP_SKIP_GT1: usize = 3;
    /// `incomplete_pkt` sub-reason: `FifoEntryFeed::try_advance_sub0` declined to advance.
    pub const INCOMP_ADV_FAIL: usize = 4;
    /// `incomplete_pkt` sub-reason: non-HLE inline macro split across entries.
    pub const INCOMP_NON_HLE: usize = 5;
    /// `incomplete_pkt` sub-reason: plain/FIFO/engine register packet split across entries.
    pub const INCOMP_REG_PKT: usize = 6;

    const INCOMP_COUNT: usize = 7;
    const INCOMP_NAMES: [&str; INCOMP_COUNT] = [
        "no_feed",
        "non_oneinc",
        "wrong_len",
        "skip_gt1",
        "adv_fail",
        "non_hle",
        "reg_pkt",
    ];

    /// `reg_loop` bucket: plain register writes (`CLASS_PLAIN`).
    pub const REG_PLAIN: usize = 0;
    /// `reg_loop` bucket: `CLASS_UBO_BIND` packets.
    pub const REG_UBO_BIND: usize = 1;
    /// `reg_loop` bucket: `CLASS_UBO_UPDATE` bulk/immd inline UBO updates.
    pub const REG_UBO_UPD: usize = 2;
    /// `reg_loop` bucket: Ampere `CLASS_ROOT_TABLE` selector/load bursts.
    pub const REG_ROOT_TBL: usize = 3;
    /// `reg_loop` bucket: `CLASS_SIDE_EFFECT`, `VB_ELEMENT_*`, and inline `< 0x60` FIFO writes.
    pub const REG_SIDE_EFF: usize = 4;
    /// `reg_loop` bucket: `CLASS_DRAW` / `CLASS_FULL_DEPS` (slow path via `fast_deps.full()`).
    pub const REG_FULL_DEPS: usize = 5;
    /// `reg_loop` bucket: `FifoEntryFeed::try_advance_sub0` (`AdvanceEnd` / `AdvanceSplit`).
    pub const REG_ADVANCE: usize = 6;
    /// `reg_loop` bucket: `CLASS_REPORT` fast path via `fast_deps.report_deps()`.
    pub const REG_REPORT: usize = 7;

    const REG_BUCKET_COUNT: usize = 8;
    const REG_BUCKET_NAMES: [&str; REG_BUCKET_COUNT] = [
        "plain",
        "ubo_bind",
        "ubo_upd",
        "root_tbl",
        "side_eff",
        "full_deps",
        "advance",
        "report",
    ];

    const REASON_COUNT: usize = 10;
    const REASON_NAMES: [&str; REASON_COUNT] = [
        "end_of_cb",
        "non_sub0",
        "lt_engine",
        "odd_macro",
        "non_inline_macro",
        "incomplete_pkt",
        "needs_deps",
        "deferred_or_skip",
        "sem_yield",
        "other",
    ];

    const HLE_FN_COUNT: usize = 51;
    const HLE_FN_NAMES: [&str; HLE_FN_COUNT] = [
        "None",
        "AmpereBindUniformBuffer",
        "AmpereBindShaderProgram",
        "AmpereClearSurfaceLayered",
        "AmpereUpdateTscCache",
        "AmpereUpdateUniformBufferState",
        "AmpereSetClipDistances",
        "AmpereSetRenderEnableCondition",
        "AmpereSetBlendSwizzle",
        "AmpereSetClearBlitState",
        "AmpereUpdateUniformBufferStateCbu",
        "AmpereUnbindShaderProgram",
        "AmpereDrawArrays",
        "AmpereDrawMeshTasks",
        "AmpereDrawMeshTasksIndirect",
        "AmpereMultiDrawMeshTasksIndirectCount",
        "AmpereDrawArraysIndirect",
        "AmpereMultiDrawElementsIndirectCount",
        "AmpereSetRtControl",
        "AmpereWriteDram1",
        "AmpereWriteDram2",
        "AmpereDispatchInlineQmd",
        "AmpereComputeUploadInlineUbo",
        "AmpereSetRasterStateFlag",
        "AmpereSetVertexAttribs",
        "AmpereSetVertexBuffers",
        "AmpereWriteDramBulk",
        "AmpereSetRenderEnableFlag",
        "AmpereUpdateMaskedStateFlag",
        "BindShaderProgram",
        "BindUniformBuffer",
        "ClearColor",
        "ClearDepthStencil",
        "ConditionalRenderCompare",
        "DrawArrays",
        "DrawArraysIndirect",
        "MultiDrawArraysIndirectCount",
        "DrawArraysInstanced",
        "DrawElements",
        "DrawElementsInstanced",
        "DrawElementsIndirect",
        "MultiDrawElementsIndirectCount",
        "NoOp",
        "SetComputeIndirectGrid",
        "UpdateBlendState",
        "UpdateColorMasks",
        "UpdateUniformBufferState",
        "UpdateUniformBufferStateCbu",
        "UpdateUniformBufferStateCbuV2",
        "AmpereComputePatchAndScheduleQmd",
        "AmpereSetScissorEnableAndBounds",
    ];

    #[inline]
    const fn hle_fn_index(func: MacroHleFunctionName) -> usize {
        match func {
            MacroHleFunctionName::None => 0,
            MacroHleFunctionName::AmpereBindUniformBuffer => 1,
            MacroHleFunctionName::AmpereBindShaderProgram => 2,
            MacroHleFunctionName::AmpereClearSurfaceLayered => 3,
            MacroHleFunctionName::AmpereUpdateTscCache => 4,
            MacroHleFunctionName::AmpereUpdateUniformBufferState => 5,
            MacroHleFunctionName::AmpereSetClipDistances => 6,
            MacroHleFunctionName::AmpereSetRenderEnableCondition => 7,
            MacroHleFunctionName::AmpereSetBlendSwizzle => 8,
            MacroHleFunctionName::AmpereSetClearBlitState => 9,
            MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu => 10,
            MacroHleFunctionName::AmpereUnbindShaderProgram => 11,
            MacroHleFunctionName::AmpereDrawArrays => 12,
            MacroHleFunctionName::AmpereDrawMeshTasks => 13,
            MacroHleFunctionName::AmpereDrawMeshTasksIndirect => 14,
            MacroHleFunctionName::AmpereMultiDrawMeshTasksIndirectCount => 15,
            MacroHleFunctionName::AmpereDrawArraysIndirect => 16,
            MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount => 17,
            MacroHleFunctionName::AmpereSetRtControl => 18,
            MacroHleFunctionName::AmpereWriteDram1 => 19,
            MacroHleFunctionName::AmpereWriteDram2 => 20,
            MacroHleFunctionName::AmpereDispatchInlineQmd => 21,
            MacroHleFunctionName::AmpereComputeUploadInlineUbo => 22,
            MacroHleFunctionName::AmpereSetRasterStateFlag => 23,
            MacroHleFunctionName::AmpereSetVertexAttribs => 24,
            MacroHleFunctionName::AmpereSetVertexBuffers => 25,
            MacroHleFunctionName::AmpereWriteDramBulk => 26,
            MacroHleFunctionName::AmpereSetRenderEnableFlag => 27,
            MacroHleFunctionName::AmpereUpdateMaskedStateFlag => 28,
            MacroHleFunctionName::BindShaderProgram => 29,
            MacroHleFunctionName::BindUniformBuffer => 30,
            MacroHleFunctionName::ClearColor => 31,
            MacroHleFunctionName::ClearDepthStencil => 32,
            MacroHleFunctionName::ConditionalRenderCompare => 33,
            MacroHleFunctionName::DrawArrays => 34,
            MacroHleFunctionName::DrawArraysIndirect => 35,
            MacroHleFunctionName::MultiDrawArraysIndirectCount => 36,
            MacroHleFunctionName::DrawArraysInstanced => 37,
            MacroHleFunctionName::DrawElements => 38,
            MacroHleFunctionName::DrawElementsInstanced => 39,
            MacroHleFunctionName::DrawElementsIndirect => 40,
            MacroHleFunctionName::MultiDrawElementsIndirectCount => 41,
            MacroHleFunctionName::NoOp => 42,
            MacroHleFunctionName::SetComputeIndirectGrid => 43,
            MacroHleFunctionName::UpdateBlendState => 44,
            MacroHleFunctionName::UpdateColorMasks => 45,
            MacroHleFunctionName::UpdateUniformBufferState => 46,
            MacroHleFunctionName::UpdateUniformBufferStateCbu => 47,
            MacroHleFunctionName::UpdateUniformBufferStateCbuV2 => 48,
            MacroHleFunctionName::AmpereComputePatchAndScheduleQmd => 49,
            MacroHleFunctionName::AmpereSetScissorEnableAndBounds => 50,
        }
    }

    static ENABLED: OnceLock<bool> = OnceLock::new();
    static BURST_CNT: AtomicU64 = AtomicU64::new(0);
    static BREAK_REASONS: [AtomicU64; REASON_COUNT] = [const { AtomicU64::new(0) }; REASON_COUNT];
    static LT_ENGINE_METHODS: [AtomicU64; 0x60] = [const { AtomicU64::new(0) }; 0x60];
    static INLINE_HLE_CNT: AtomicU64 = AtomicU64::new(0);
    static INLINE_HLE_NS: AtomicU64 = AtomicU64::new(0);
    static INLINE_HLE_FN_CNT: [AtomicU64; HLE_FN_COUNT] =
        [const { AtomicU64::new(0) }; HLE_FN_COUNT];
    static INLINE_HLE_FN_NS: [AtomicU64; HLE_FN_COUNT] =
        [const { AtomicU64::new(0) }; HLE_FN_COUNT];
    static INLINE_NON_HLE_CNT: AtomicU64 = AtomicU64::new(0);
    static INLINE_NON_HLE_NS: AtomicU64 = AtomicU64::new(0);
    static IN_SUB0_SPLIT_CNT: AtomicU64 = AtomicU64::new(0);
    static IN_SUB0_SPLIT_NS: AtomicU64 = AtomicU64::new(0);
    static SPLIT_MACRO_FAST_CNT: AtomicU64 = AtomicU64::new(0);
    static SPLIT_MACRO_FAST_NS: AtomicU64 = AtomicU64::new(0);
    static INCOMP_REASONS: [AtomicU64; INCOMP_COUNT] = [const { AtomicU64::new(0) }; INCOMP_COUNT];
    static SUB0_TOTAL_NS: AtomicU64 = AtomicU64::new(0);
    const PKT_SITE_SLOTS: usize = 32;

    static REG_BUCKET_CNT: [AtomicU64; REG_BUCKET_COUNT] =
        [const { AtomicU64::new(0) }; REG_BUCKET_COUNT];
    static REG_BUCKET_NS: [AtomicU64; REG_BUCKET_COUNT] =
        [const { AtomicU64::new(0) }; REG_BUCKET_COUNT];
    static SIDE_EFF_SITE_KEY: [AtomicU64; PKT_SITE_SLOTS] =
        [const { AtomicU64::new(0) }; PKT_SITE_SLOTS];
    static SIDE_EFF_SITE_CNT: [AtomicU64; PKT_SITE_SLOTS] =
        [const { AtomicU64::new(0) }; PKT_SITE_SLOTS];
    static SIDE_EFF_SITE_NS: [AtomicU64; PKT_SITE_SLOTS] =
        [const { AtomicU64::new(0) }; PKT_SITE_SLOTS];
    static FULL_DEPS_SITE_KEY: [AtomicU64; PKT_SITE_SLOTS] =
        [const { AtomicU64::new(0) }; PKT_SITE_SLOTS];
    static FULL_DEPS_SITE_CNT: [AtomicU64; PKT_SITE_SLOTS] =
        [const { AtomicU64::new(0) }; PKT_SITE_SLOTS];
    static FULL_DEPS_SITE_NS: [AtomicU64; PKT_SITE_SLOTS] =
        [const { AtomicU64::new(0) }; PKT_SITE_SLOTS];
    static PB_CLEAN_HITS: AtomicU64 = AtomicU64::new(0);
    static PB_CLEAN_MISSES: AtomicU64 = AtomicU64::new(0);
    static OUTER_SUB0_HLE_NS: AtomicU64 = AtomicU64::new(0);
    static OUTER_NON_HLE_CNT: AtomicU64 = AtomicU64::new(0);
    static OUTER_NON_HLE_NS: AtomicU64 = AtomicU64::new(0);
    static OUTER_GPFIFO_NS: AtomicU64 = AtomicU64::new(0);
    static NON_INLINE_HLE_CNT: [AtomicU64; HLE_FN_COUNT] =
        [const { AtomicU64::new(0) }; HLE_FN_COUNT];
    static NON_INLINE_HLE_NS: [AtomicU64; HLE_FN_COUNT] =
        [const { AtomicU64::new(0) }; HLE_FN_COUNT];

    /// Returns `true` when `RYUJINX_DIAG_STATS` is enabled in the environment.
    #[inline]
    pub fn enabled() -> bool {
        *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
    }

    #[inline]
    pub fn record_break(reason: usize) {
        BURST_CNT.fetch_add(1, Ordering::Relaxed);
        if reason < REASON_COUNT {
            BREAK_REASONS[reason].fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_lt_engine_method(method: usize) {
        if method < LT_ENGINE_METHODS.len() {
            LT_ENGINE_METHODS[method].fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_inline_hle_fn_weighted(func: MacroHleFunctionName, count: u64, ns: u64) {
        INLINE_HLE_CNT.fetch_add(count, Ordering::Relaxed);
        INLINE_HLE_NS.fetch_add(ns, Ordering::Relaxed);
        let idx = hle_fn_index(func);
        INLINE_HLE_FN_CNT[idx].fetch_add(count, Ordering::Relaxed);
        INLINE_HLE_FN_NS[idx].fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_in_sub0_split_weighted(count: u64, ns: u64) {
        IN_SUB0_SPLIT_CNT.fetch_add(count, Ordering::Relaxed);
        IN_SUB0_SPLIT_NS.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_split_macro_fast_weighted(count: u64, ns: u64) {
        SPLIT_MACRO_FAST_CNT.fetch_add(count, Ordering::Relaxed);
        SPLIT_MACRO_FAST_NS.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_incomp_reason(sub: usize) {
        if sub < INCOMP_COUNT {
            INCOMP_REASONS[sub].fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn record_inline_non_hle(ns: u64) {
        INLINE_NON_HLE_CNT.fetch_add(1, Ordering::Relaxed);
        INLINE_NON_HLE_NS.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_sub0_total_ns(ns: u64) {
        SUB0_TOTAL_NS.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_reg_bucket_weighted(bucket: usize, count: u64, ns: u64) {
        if bucket < REG_BUCKET_COUNT {
            REG_BUCKET_CNT[bucket].fetch_add(count, Ordering::Relaxed);
            REG_BUCKET_NS[bucket].fetch_add(ns, Ordering::Relaxed);
        }
    }

    fn record_pkt_site(
        keys: &[AtomicU64; PKT_SITE_SLOTS],
        cnts: &[AtomicU64; PKT_SITE_SLOTS],
        nss: &[AtomicU64; PKT_SITE_SLOTS],
        method: usize,
        span: usize,
        class: u8,
        count: u64,
        ns: u64,
    ) {
        let key = (1u64 << 48)
            | (u64::from(class) << 32)
            | ((span.min(0xFFFF) as u64) << 16)
            | (method.min(0xFFFF) as u64);
        let start = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59) as usize;
        for probe in 0..PKT_SITE_SLOTS {
            let idx = (start + probe) & (PKT_SITE_SLOTS - 1);
            let cur = keys[idx].load(Ordering::Relaxed);
            if cur == key {
                cnts[idx].fetch_add(count, Ordering::Relaxed);
                nss[idx].fetch_add(ns, Ordering::Relaxed);
                return;
            }
            if cur == 0 {
                let claimed = match keys[idx].compare_exchange(
                    0,
                    key,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => true,
                    Err(existing) => existing == key,
                };
                if claimed {
                    cnts[idx].fetch_add(count, Ordering::Relaxed);
                    nss[idx].fetch_add(ns, Ordering::Relaxed);
                    return;
                }
            }
        }
    }

    #[inline]
    pub fn record_side_eff_site(method: usize, span: usize, class: u8, count: u64, ns: u64) {
        record_pkt_site(
            &SIDE_EFF_SITE_KEY,
            &SIDE_EFF_SITE_CNT,
            &SIDE_EFF_SITE_NS,
            method,
            span,
            class,
            count,
            ns,
        );
    }

    #[inline]
    pub fn record_full_deps_site(method: usize, span: usize, class: u8, count: u64, ns: u64) {
        record_pkt_site(
            &FULL_DEPS_SITE_KEY,
            &FULL_DEPS_SITE_CNT,
            &FULL_DEPS_SITE_NS,
            method,
            span,
            class,
            count,
            ns,
        );
    }

    #[inline]
    pub fn record_pb_clean(hit: bool) {
        if hit {
            PB_CLEAN_HITS.fetch_add(1, Ordering::Relaxed);
        } else {
            PB_CLEAN_MISSES.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn dump_pkt_sites(
        label: &str,
        keys: &[AtomicU64; PKT_SITE_SLOTS],
        cnts: &[AtomicU64; PKT_SITE_SLOTS],
        nss: &[AtomicU64; PKT_SITE_SLOTS],
    ) {
        let mut entries: Vec<(u64, u64, u64)> = (0..PKT_SITE_SLOTS)
            .filter_map(|i| {
                let k = keys[i].load(Ordering::Relaxed);
                let c = cnts[i].load(Ordering::Relaxed);
                (k != 0 && c > 0).then(|| (k, c, nss[i].load(Ordering::Relaxed)))
            })
            .collect();
        if entries.is_empty() {
            return;
        }
        entries.sort_unstable_by_key(|&(_, _, ns)| std::cmp::Reverse(ns));
        entries.truncate(6);
        let parts: Vec<String> = entries
            .iter()
            .map(|&(k, c, ns)| {
                let m = k & 0xFFFF;
                let sp = (k >> 16) & 0xFFFF;
                let cl = (k >> 32) & 0xFF;
                format!(
                    "m={m:#05x}(sp={sp},cl={cl:#04x})={:.1}ms({c})",
                    ns as f64 / 1e6
                )
            })
            .collect();
        eprintln!("[{label}] {}", parts.join(" "));
    }

    #[inline]
    pub fn record_outer_sub0_hle(func: MacroHleFunctionName, ns: u64) {
        let idx = hle_fn_index(func);
        NON_INLINE_HLE_CNT[idx].fetch_add(1, Ordering::Relaxed);
        NON_INLINE_HLE_NS[idx].fetch_add(ns, Ordering::Relaxed);
        OUTER_SUB0_HLE_NS.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_outer_non_hle(ns: u64) {
        OUTER_NON_HLE_CNT.fetch_add(1, Ordering::Relaxed);
        OUTER_NON_HLE_NS.fetch_add(ns, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_outer_gpfifo_ns(ns: u64) {
        OUTER_GPFIFO_NS.fetch_add(ns, Ordering::Relaxed);
    }

    /// Emits `[diag-sub0-break]` summary lines when `RYUJINX_DIAG_STATS` is enabled.
    pub fn dump() {
        if !enabled() {
            return;
        }
        let bursts = BURST_CNT.load(Ordering::Relaxed);
        let outer_hle_ns = OUTER_SUB0_HLE_NS.load(Ordering::Relaxed);
        let outer_gpfifo_ns = OUTER_GPFIFO_NS.load(Ordering::Relaxed);
        if bursts == 0 && outer_hle_ns == 0 && outer_gpfifo_ns == 0 {
            return;
        }
        let inline_hle_c = INLINE_HLE_CNT.load(Ordering::Relaxed);
        let inline_hle_ns = INLINE_HLE_NS.load(Ordering::Relaxed);
        let inline_mme_c = INLINE_NON_HLE_CNT.load(Ordering::Relaxed);
        let inline_mme_ns = INLINE_NON_HLE_NS.load(Ordering::Relaxed);
        let in_sub0_split_c = IN_SUB0_SPLIT_CNT.load(Ordering::Relaxed);
        let in_sub0_split_ns = IN_SUB0_SPLIT_NS.load(Ordering::Relaxed);
        let split_fast_c = SPLIT_MACRO_FAST_CNT.load(Ordering::Relaxed);
        let split_fast_ns = SPLIT_MACRO_FAST_NS.load(Ordering::Relaxed);
        let sub0_total_ns = SUB0_TOTAL_NS.load(Ordering::Relaxed);
        // Subtract aggregate sampled inline HLE + exact inline MME totals once
        // at dump time rather than per-burst `saturating_sub`, avoiding the
        // Jensen's-inequality upward bias when 1-in-64 sampling misses a burst.
        let reg_loop_ns = sub0_total_ns
            .saturating_sub(inline_hle_ns)
            .saturating_sub(inline_mme_ns);
        let outer_mme_c = OUTER_NON_HLE_CNT.load(Ordering::Relaxed);
        let outer_mme_ns = OUTER_NON_HLE_NS.load(Ordering::Relaxed);

        let mut reasons: Vec<(usize, u64)> = (0..REASON_COUNT)
            .filter_map(|i| {
                let c = BREAK_REASONS[i].load(Ordering::Relaxed);
                (c > 0).then_some((i, c))
            })
            .collect();
        reasons.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
        let reasons_s: Vec<String> = reasons
            .iter()
            .map(|&(i, c)| format!("{}={c}", REASON_NAMES[i]))
            .collect();
        eprintln!(
            "[diag-sub0-break] bursts={bursts} sub0_total={:.1}ms inline_hle={inline_hle_c}({:.1}ms) inline_mme={inline_mme_c}({:.1}ms) in_sub0_split={in_sub0_split_c}({:.1}ms) split_fast={split_fast_c}({:.1}ms) reg_loop={:.1}ms outer_hle={:.1}ms outer_mme={outer_mme_c}({:.1}ms) outer_gpfifo={:.1}ms | {}",
            sub0_total_ns as f64 / 1e6,
            inline_hle_ns as f64 / 1e6,
            inline_mme_ns as f64 / 1e6,
            in_sub0_split_ns as f64 / 1e6,
            split_fast_ns as f64 / 1e6,
            reg_loop_ns as f64 / 1e6,
            outer_hle_ns as f64 / 1e6,
            outer_mme_ns as f64 / 1e6,
            outer_gpfifo_ns as f64 / 1e6,
            reasons_s.join(" "),
        );

        let mut reg_accounted = 0u64;
        let mut reg_parts = Vec::with_capacity(REG_BUCKET_COUNT + 1);
        for (i, &name) in REG_BUCKET_NAMES.iter().enumerate() {
            let c = REG_BUCKET_CNT[i].load(Ordering::Relaxed);
            let ns = REG_BUCKET_NS[i].load(Ordering::Relaxed);
            reg_accounted = reg_accounted.saturating_add(ns);
            reg_parts.push(format!("{name}={:.1}ms({c})", ns as f64 / 1e6));
        }
        let reg_other = reg_loop_ns.saturating_sub(reg_accounted);
        reg_parts.push(format!("other={:.1}ms", reg_other as f64 / 1e6));
        let pb_hits = PB_CLEAN_HITS.load(Ordering::Relaxed);
        let pb_misses = PB_CLEAN_MISSES.load(Ordering::Relaxed);
        if pb_hits != 0 || pb_misses != 0 {
            reg_parts.push(format!("pb_clean={pb_hits}/{pb_misses}"));
        }
        eprintln!("[diag-reg-loop] {}", reg_parts.join(" "));
        dump_pkt_sites(
            "diag-side-eff-top",
            &SIDE_EFF_SITE_KEY,
            &SIDE_EFF_SITE_CNT,
            &SIDE_EFF_SITE_NS,
        );
        dump_pkt_sites(
            "diag-full-deps-top",
            &FULL_DEPS_SITE_KEY,
            &FULL_DEPS_SITE_CNT,
            &FULL_DEPS_SITE_NS,
        );

        let mut incomp: Vec<(usize, u64)> = (0..INCOMP_COUNT)
            .filter_map(|i| {
                let c = INCOMP_REASONS[i].load(Ordering::Relaxed);
                (c > 0).then_some((i, c))
            })
            .collect();
        if !incomp.is_empty() {
            incomp.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
            let incomp_s: Vec<String> = incomp
                .iter()
                .map(|&(i, c)| format!("{}={c}", INCOMP_NAMES[i]))
                .collect();
            eprintln!("[diag-sub0-incomp] {}", incomp_s.join(" "));
        }

        let mut lt_eng: Vec<(usize, u64)> = (0..LT_ENGINE_METHODS.len())
            .filter_map(|m| {
                let c = LT_ENGINE_METHODS[m].load(Ordering::Relaxed);
                (c > 0).then_some((m, c))
            })
            .collect();
        if !lt_eng.is_empty() {
            lt_eng.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
            lt_eng.truncate(6);
            let lt_s: Vec<String> = lt_eng
                .iter()
                .map(|&(m, c)| format!("{m:#04x}={c}"))
                .collect();
            eprintln!("[diag-sub0-lt-eng] {}", lt_s.join(" "));
        }

        let mut inline_top: Vec<(usize, u64, u64)> = (0..HLE_FN_COUNT)
            .filter_map(|i| {
                let c = INLINE_HLE_FN_CNT[i].load(Ordering::Relaxed);
                (c > 0).then_some((i, c, INLINE_HLE_FN_NS[i].load(Ordering::Relaxed)))
            })
            .collect();
        if !inline_top.is_empty() {
            inline_top.sort_unstable_by_key(|&(_, _, ns)| std::cmp::Reverse(ns));
            inline_top.truncate(8);
            let top_s: Vec<String> = inline_top
                .iter()
                .map(|&(i, c, ns)| format!("{}={c}({:.1}ms)", HLE_FN_NAMES[i], ns as f64 / 1e6))
                .collect();
            eprintln!("[diag-sub0-inline-top] {}", top_s.join(" "));
        }

        let mut hle_top: Vec<(usize, u64, u64)> = (0..HLE_FN_COUNT)
            .filter_map(|i| {
                let c = NON_INLINE_HLE_CNT[i].load(Ordering::Relaxed);
                (c > 0).then_some((i, c, NON_INLINE_HLE_NS[i].load(Ordering::Relaxed)))
            })
            .collect();
        if !hle_top.is_empty() {
            hle_top.sort_unstable_by_key(|&(_, _, ns)| std::cmp::Reverse(ns));
            hle_top.truncate(8);
            let top_s: Vec<String> = hle_top
                .iter()
                .map(|&(i, c, ns)| format!("{}={c}({:.1}ms)", HLE_FN_NAMES[i], ns as f64 / 1e6))
                .collect();
            eprintln!("[diag-sub0-hle-top] {}", top_s.join(" "));
        }

        crate::engine::threed::state_updater::draw_diag::dump();
    }
}

/// RAII guard tracking outer `GPFifoProcessor::process_inner` time excluding
/// time inside `write_subchannel0_packets_with_va` when `RYUJINX_DIAG_STATS=1`.
struct OuterGpfifoDiagGuard {
    start: Option<Instant>,
    sub0_ns: u64,
}

impl OuterGpfifoDiagGuard {
    #[inline]
    fn start() -> Self {
        Self {
            start: sub0_diag::enabled().then(Instant::now),
            sub0_ns: 0,
        }
    }
}

impl Drop for OuterGpfifoDiagGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(t0) = self.start {
            let total = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            sub0_diag::record_outer_gpfifo_ns(total.saturating_sub(self.sub0_ns));
        }
    }
}

/// External operations needed by the FIFO command processor.
///
/// All methods take `&self` -- use interior mutability where needed.
/// Implemented by the caller that holds engine classes and GPU context.
pub trait ProcessorContext {
    // ---- Memory ----

    /// Access the channel's GPU memory manager.
    fn memory_manager(&self) -> &MemoryManager;

    // ---- GPU context operations ----

    /// Get the current GPU timestamp (Maxwell ticks).
    fn get_timestamp(&self) -> u64;
    /// Get renderer capabilities.
    fn capabilities(&self) -> &Capabilities;
    /// Whether macro HLE is enabled.
    fn enable_macro_hle(&self) -> bool;
    /// Access synchronization manager.
    fn synchronization(&self) -> &SynchronizationManager;
    /// Create a host sync if needed.
    fn create_host_sync_if_needed(&self, flags: HostSyncFlags);
    /// Advance the context sequence number.
    fn advance_sequence(&self);
    /// Issue a pipeline barrier.
    fn pipeline_barrier(&self);
    /// Issue a pipeline command buffer barrier.
    fn pipeline_command_buffer_barrier(&self);
    /// Notify that modified textures should be refreshed.
    fn refresh_modified_textures(&self);
    /// Set flush skip count on the FIFO device.
    fn set_flush_skips(&self, count: i32);
    /// Notes that the channel acquired a semaphore or waited on a syncpoint, so
    /// that it has to see everything the guest CPU wrote up to now.
    fn note_cpu_sync(&self) {}
    /// Notes that the channel waited for the syncpoint `id` until it was reached.
    ///
    /// The default does not care whether it was the CPU that incremented it.
    fn note_syncpoint_wait(&self, _id: u32) {
        self.note_cpu_sync();
    }
    /// Increments the syncpoint `id` on behalf of the channel.
    fn increment_syncpoint(&self, id: u32) {
        self.synchronization().increment_syncpoint(id);
    }
    /// Notes that the channel wrote the semaphore at `gpu_va`, and what to if that is
    /// known.
    ///
    /// Others may wait for that, but the channel itself waited for nothing. The
    /// default does not make that difference.
    fn note_semaphore_release(&self, _gpu_va: u64, _payload: Option<u64>) {
        self.note_cpu_sync();
    }
    /// Notes that the channel acquired the semaphore at `gpu_va`, for which it had to
    /// reach `payload` (the lower half, if it has 64 bits).
    ///
    /// The default does not care whether it was the CPU that released it.
    fn note_semaphore_acquire(&self, _gpu_va: u64, _payload: u32) {
        self.note_cpu_sync();
    }
    /// Have the FIFO device woken up once a syncpoint reaches `threshold`.
    ///
    /// Returns the token to unregister that from the synchronization manager, or
    /// `None` if the threshold was reached already. The default does nothing, in
    /// which case the device only notices by polling.
    fn wake_on_syncpoint(&self, _id: u32, _threshold: u32) -> Option<u64> {
        None
    }

    // ---- Engine dispatch ----

    /// Write to an engine subchannel register. `fifo_class` is the channel's
    /// GPFIFO class, threaded through so 3D-engine draw callbacks can create
    /// pending `WaitForIdle` syncs (C# `ThreedClass.UpdateState` ->
    /// `_fifoClass.CreatePendingSyncs`), exactly like `execute_macro`.
    fn write_subchannel(
        &self,
        subchannel: i32,
        byte_offset: i32,
        argument: i32,
        fifo_class: &mut GPFifoClass,
    );
    /// Batched register write for contiguous engine method bursts on subchannel 0
    /// (`offset` in `0x60..0xe00`). Default implementation falls back to per-word
    /// [`Self::write_subchannel`] calls.
    fn write_subchannel0_batch(
        &self,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        fifo_class: &mut GPFifoClass,
    ) {
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &arg in data {
            self.write_subchannel(0, method * 4, arg, fifo_class);
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
    }
    /// Batched register write for contiguous engine method bursts on non-zero
    /// subchannels (`1` = compute, `2` = I2M, `3` = 2D, `4` = DMA) whose
    /// methods stay within `0x60..0xe00` or the Ampere report-semaphore window
    /// (`0x56..=0x5a`). Default implementation falls back to per-word
    /// [`Self::write_subchannel`] calls.
    fn write_subchannel_batch(
        &self,
        subchannel: i32,
        start_method: i32,
        non_incrementing: bool,
        increment_once: bool,
        data: &[i32],
        fifo_class: &mut GPFifoClass,
    ) {
        let mut method = start_method;
        let mut non_inc = non_incrementing;
        for &arg in data {
            self.write_subchannel(subchannel, method * 4, arg, fifo_class);
            if !non_inc {
                method += 1;
            }
            if increment_once {
                non_inc = true;
            }
        }
    }
    /// Applies as many leading packets of `words` as possible that only write
    /// subchannel-0 registers. `words` starts at a packet header.
    ///
    /// Purely an optimization: consuming nothing (the default) sends every packet
    /// through [`Self::write_subchannel`] / [`Self::write_subchannel0_batch`].
    fn write_subchannel0_packets(
        &self,
        _words: &[i32],
        _fifo_class: &mut GPFifoClass,
    ) -> PacketBurst {
        PacketBurst::default()
    }
    /// Like [`Self::write_subchannel0_packets`], also supplying the GPU virtual
    /// address of `words[0]` (so indirect draw HLE macros can run inline with
    /// exact parameter addresses) and whether inline macro execution is allowed
    /// (`false` only while `flush_skips` is active).
    fn write_subchannel0_packets_with_va(
        &self,
        _base_gpu_va: u64,
        words: &[i32],
        fifo_class: &mut GPFifoClass,
        _allow_inline_macros: bool,
    ) -> PacketBurst {
        self.write_subchannel0_packets(words, fifo_class)
    }
    /// Multi-entry variant of [`Self::write_subchannel0_packets_with_va`] that
    /// streams directly across consecutive pushbuffer entries from `feed`,
    /// starting at word `start_idx` of `feed.current_words()`.
    fn write_subchannel0_packets_with_feed(
        &self,
        start_idx: usize,
        fifo_class: &mut GPFifoClass,
        allow_inline_macros: bool,
        feed: &mut dyn FifoEntryFeed,
    ) -> MultiEntryBurst {
        let (base_gpu_va, words) = feed.current_words();
        let gpu_va = base_gpu_va.wrapping_add((start_idx as u64) * 4);
        let burst = self.write_subchannel0_packets_with_va(
            gpu_va,
            &words[start_idx..],
            fifo_class,
            allow_inline_macros,
        );
        MultiEntryBurst {
            consumed: start_idx + burst.consumed,
            released: burst.released,
            advanced_entries: 0,
        }
    }
    /// Bulk load inline data to a subchannel engine.
    fn load_inline_data(&self, subchannel: i32, data: &[i32]);
    /// Fast constant buffer update on subchannel 0 (3D class).
    fn constant_buffer_update(&self, data: &[i32]);
    /// Flush dirty UBOs on the 3D class.
    fn flush_ubo_dirty(&self);
    /// Hook called at the normal end of a GPFIFO command buffer entry.
    ///
    /// Default flushes dirty UBOs immediately; batch-scoped sessions that flush
    /// on draw, compute, DMA, sync, cache release, and session drop may defer
    /// across consecutive entries of the same channel so contiguous inline UBO
    /// writes coalesce.
    fn end_command_buffer(&self) {
        self.flush_ubo_dirty();
    }
    /// Perform deferred draws on the 3D class.
    fn perform_deferred_draws(&self);
    /// Set shadow RAM control mode.
    fn set_shadow_ram_control(&self, control: i32);
    /// Notify engines that this channel bound a Turing/Ampere (`0xC5xx`/`0xC7xx`) class.
    fn set_ampere_mode(&self, _enabled: bool) {}
    /// Force all engine state dirty (channel switch).
    fn force_all_dirty(&self);
    /// Execute a macro on the engine associated with the given subchannel.
    fn execute_macro(&self, subchannel: i32, macro_index: usize, fifo_class: &mut GPFifoClass);
    /// Execute a macro whose trailing arguments reside contiguously in
    /// `rest_args` starting at `rest_va`.
    ///
    /// Default implementation queues `rest_args` into `fifo_class` and calls
    /// [`Self::execute_macro`]; production contexts override this to pass the
    /// slice directly without `VecDeque<FifoWord>` staging.
    fn execute_macro_slice(
        &self,
        subchannel: i32,
        macro_index: usize,
        rest_va: u64,
        rest_args: &[i32],
        fifo_class: &mut GPFifoClass,
    ) {
        if !rest_args.is_empty() {
            fifo_class.mme_push_arguments(macro_index, rest_va, rest_args);
        }
        self.execute_macro(subchannel, macro_index, fifo_class);
    }
    /// Executes a pending subchannel-0 split macro whose remaining arguments
    /// reside contiguously in `rest_args` starting at `rest_va` (such as an
    /// indirect draw split across GPFIFO entries N and N+1), and optionally
    /// continues directly into any leading subchannel-0 packets in `tail_words`
    /// without dropping engine borrows.
    #[allow(clippy::too_many_arguments)]
    fn execute_pending_sub0_macro_and_continue(
        &self,
        macro_index: usize,
        rest_va: u64,
        rest_args: &[i32],
        tail_gpu_va: u64,
        tail_words: &[i32],
        fifo_class: &mut GPFifoClass,
        allow_inline_macros: bool,
    ) -> PacketBurst {
        let _ = (tail_gpu_va, tail_words, allow_inline_macros);
        self.execute_macro_slice(0, macro_index, rest_va, rest_args, fifo_class);
        self.perform_deferred_draws();
        PacketBurst::default()
    }
}

/// Internal DMA state machine for tracking method dispatches.
#[derive(Debug, Default)]
struct DmaState {
    /// Current method offset.
    method: i32,
    /// Current subchannel.
    sub_channel: i32,
    /// Remaining method words to process.
    method_count: i32,
    /// Whether method address is non-incrementing.
    non_incrementing: bool,
    /// Whether to increment once then become non-incrementing.
    increment_once: bool,
}

/// A syncpoint wait that the channel yielded on.
#[derive(Debug)]
struct SyncpointWait {
    id: u32,
    threshold: u32,
    /// When the channel first reached the wait.
    since: Instant,
    /// Token of the registered wake-up, if any.
    waker: Option<u64>,
}

/// GPU FIFO command processor.
///
/// Parses push buffer command streams and dispatches register writes
/// to the appropriate engine subchannels.
pub struct GPFifoProcessor {
    /// FIFO class handler (registers + macros).
    fifo_class: GPFifoClass,
    /// DMA state machine.
    dma_state: DmaState,
    /// Syncpoint wait that the next command is blocked on.
    syncpoint_wait: Option<SyncpointWait>,
    /// Whether this channel set flush skips that it did not take back yet.
    ///
    /// The command buffers of a macro call may be processed one by one, so this
    /// has to outlive each of them.
    flush_skips_active: bool,
}

impl GPFifoProcessor {
    /// Creates a new FIFO command processor.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fifo_class: GPFifoClass::new(),
            dma_state: DmaState::default(),
            syncpoint_wait: None,
            flush_skips_active: false,
        }
    }

    /// Sets the flush skips for the arguments of a macro.
    fn set_flush_skips<C: ProcessorContext + ?Sized>(&mut self, count: i32, ctx: &C) {
        ctx.set_flush_skips(count);
        self.flush_skips_active = count != 0;
    }

    /// Whether processing the rest of a yielded command buffer would only yield
    /// again, because the syncpoint it waits for was not reached yet.
    #[must_use]
    pub fn is_waiting_on_syncpoint(&self, synchronization: &SynchronizationManager) -> bool {
        self.syncpoint_wait.as_ref().is_some_and(|wait| {
            !synchronization.is_syncpoint_reached(wait.id, wait.threshold)
                && wait.since.elapsed() < SYNCPOINT_WAIT_TIMEOUT
        })
    }

    /// Checks a syncpoint wait command without blocking the calling thread.
    ///
    /// Returns `true` if the channel has to yield and run the command again later.
    fn yield_on_syncpoint<C: ProcessorContext + ?Sized>(
        &mut self,
        id: u32,
        threshold: u32,
        ctx: &C,
    ) -> bool {
        let synchronization = ctx.synchronization();
        let previous = self
            .syncpoint_wait
            .take()
            .filter(|wait| wait.id == id && wait.threshold == threshold);
        if synchronization.is_syncpoint_reached(id, threshold) {
            return false;
        }

        let wait = if let Some(wait) = previous {
            if wait.since.elapsed() >= SYNCPOINT_WAIT_TIMEOUT {
                tracing::error!(
                    "Wait on syncpoint {id} for threshold {threshold} took more than {}ms, resuming",
                    SYNCPOINT_WAIT_TIMEOUT.as_millis()
                );
                if let Some(waker) = wait.waker {
                    synchronization.unregister_callback(id, waker);
                }
                return false;
            }
            wait
        } else {
            let wait = SyncpointWait {
                id,
                threshold,
                since: Instant::now(),
                waker: ctx.wake_on_syncpoint(id, threshold),
            };
            // It may have been reached before the wake-up was registered.
            if synchronization.is_syncpoint_reached(id, threshold) {
                return false;
            }
            wait
        };
        self.syncpoint_wait = Some(wait);
        true
    }

    /// Returns a shared reference to the FIFO class.
    #[must_use]
    pub const fn fifo_class(&self) -> &GPFifoClass {
        &self.fifo_class
    }

    /// Returns a mutable reference to the FIFO class.
    pub const fn fifo_class_mut(&mut self) -> &mut GPFifoClass {
        &mut self.fifo_class
    }

    /// Creates any pending syncs from `WaitForIdle` commands.
    pub fn create_pending_syncs(&mut self, ctx: &dyn ProcessorContext) {
        if self.fifo_class.create_pending_syncs() {
            ctx.create_host_sync_if_needed(HostSyncFlags::NONE);
        }
    }

    /// Forces all engine state dirty (called on channel switch).
    pub fn force_all_dirty(&self, ctx: &dyn ProcessorContext) {
        ctx.force_all_dirty();
    }

    /// Processes a command buffer (dynamic-dispatch wrapper).
    pub fn process(
        &mut self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        ctx: &dyn ProcessorContext,
    ) {
        self.process_with(base_gpu_va, command_buffer, ctx);
    }

    /// Processes a command buffer with a statically dispatched [`ProcessorContext`]
    /// so hot-path register writes and batches inline directly without vtable calls.
    pub fn process_with<C: ProcessorContext + ?Sized>(
        &mut self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        ctx: &C,
    ) {
        let _ = self.process_inner(
            base_gpu_va,
            command_buffer,
            ctx,
            SemaphoreAcquireMode::BlockingWait,
            false,
        );
    }

    /// Processes a command buffer cooperatively, returning `Some(resume_index)`
    /// if the channel blocked on an unsatisfied cross-channel GPU semaphore
    /// acquire or syncpoint wait and should yield to other channels before
    /// retrying at `resume_index`.
    ///
    /// It also yields in front of the command after a semaphore release that a
    /// blocked channel acquires, as a later one may overwrite the value. Which of
    /// them it was is passed to the FIFO device through [`report_yield`].
    ///
    /// When `force_first_sem` is `true`, the first unsatisfied semaphore acquire
    /// is stepped past (deadlock timeout fallback) while subsequent ones remain
    /// yieldable. Syncpoint waits are not affected by it: whatever they wait for
    /// may well take longer, so they have a timeout of their own.
    pub fn process_yieldable<C: ProcessorContext + ?Sized>(
        &mut self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        ctx: &C,
        force_first_sem: bool,
    ) -> Option<usize> {
        self.process_inner(
            base_gpu_va,
            command_buffer,
            ctx,
            SemaphoreAcquireMode::Yield,
            force_first_sem,
        )
    }

    /// Processes all consecutive same-channel entries yielded by `feed` inside
    /// one locked processor session, allowing subchannel-0 bursts to stream
    /// continuously across entry boundaries without exiting the 3D engine loop.
    pub fn process_batch_yieldable<C: ProcessorContext + ?Sized>(
        &mut self,
        feed: &mut dyn FifoEntryFeed,
        ctx: &C,
        on_submission: &mut dyn FnMut(SubmissionSerial),
        on_release_shared: &mut dyn FnMut(),
        try_clean_read: &mut dyn FnMut(u64, usize) -> bool,
    ) {
        static PB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let pb_trace = *PB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_PB_TRACE").is_some());
        if pb_trace {
            let mut yield_at = None;
            while let Some((base_gpu_va, force_first_sem)) =
                feed.finish_and_next(yield_at, on_submission, on_release_shared, try_clean_read)
            {
                let (_, words) = feed.current_words();
                yield_at = self.process_inner(
                    base_gpu_va,
                    words,
                    ctx,
                    SemaphoreAcquireMode::Yield,
                    force_first_sem,
                );
            }
            return;
        }

        let mut diag_guard = OuterGpfifoDiagGuard::start();
        let mut yield_at = None;
        while let Some((_, mut force_first_sem)) =
            feed.finish_and_next(yield_at, on_submission, on_release_shared, try_clean_read)
        {
            yield_at = None;
            let mut released = false;
            let mut index = 0usize;
            loop {
                let (base_gpu_va, command) = {
                    let (va, cb) = feed.current_words();
                    if index >= cb.len() {
                        break;
                    }
                    (va, cb[index])
                };

                if released && blocked_acquire_ready() {
                    ctx.flush_ubo_dirty();
                    report_yield(YieldReason::Released);
                    yield_at = Some(index);
                    break;
                }
                released = false;

                let mut gpu_va = base_gpu_va.wrapping_add((index as u64) * 4);

                if self.dma_state.method_count != 0 {
                    let (_, command_buffer) = feed.current_words();
                    if self.try_fast_i2m_buffer_update(command_buffer, &mut index, ctx) {
                        index += 1;
                        continue;
                    }

                    if let Some(burst_released) =
                        self.try_write_engine_burst(command_buffer, &mut index, true, ctx)
                    {
                        released = burst_released;
                        continue;
                    }

                    if self.dma_state.non_incrementing
                        && self.dma_state.method >= MACRO_METHOD_START
                        && (self.dma_state.method & 1) != 0
                    {
                        let macro_index =
                            ((self.dma_state.method >> 1) & MACRO_INDEX_MASK) as usize;
                        let rem = self.dma_state.method_count as usize;
                        let available = command_buffer.len() - index;
                        if rem >= 1
                            && available >= rem
                            && self.fifo_class.is_macro_pending(macro_index)
                        {
                            let sub_channel = self.dma_state.sub_channel;
                            self.dma_state.method_count = 0;
                            if self.flush_skips_active {
                                self.set_flush_skips(0, ctx);
                            }
                            let rest_args = &command_buffer[index..index + rem];
                            let tail_idx = index + rem;
                            if sub_channel == 0 {
                                let split_t0 = diag_guard.start.map(|_| Instant::now());
                                let burst = ctx.execute_pending_sub0_macro_and_continue(
                                    macro_index,
                                    gpu_va,
                                    rest_args,
                                    base_gpu_va.wrapping_add((tail_idx as u64) * 4),
                                    &command_buffer[tail_idx..],
                                    &mut self.fifo_class,
                                    !self.flush_skips_active,
                                );
                                if let Some(t0) = split_t0 {
                                    let elapsed =
                                        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                                    diag_guard.sub0_ns = diag_guard.sub0_ns.saturating_add(elapsed);
                                    sub0_diag::record_split_macro_fast_weighted(1, elapsed);
                                }
                                released = if burst.consumed == 0 {
                                    !self.fifo_class.is_macro_hle(macro_index)
                                } else {
                                    burst.released
                                };
                                index = tail_idx + burst.consumed;
                            } else {
                                ctx.execute_macro_slice(
                                    sub_channel,
                                    macro_index,
                                    gpu_va,
                                    rest_args,
                                    &mut self.fifo_class,
                                );
                                ctx.perform_deferred_draws();
                                released = true;
                                index = tail_idx;
                            }
                            continue;
                        }
                        if self.dma_state.method_count > 1 {
                            let count = (rem - 1).min(available);
                            self.fifo_class.mme_push_arguments(
                                macro_index,
                                gpu_va,
                                &command_buffer[index..index + count],
                            );
                            self.dma_state.method_count -= count as i32;
                            index += count;
                            continue;
                        }
                    }

                    let is_last = self.dma_state.method_count <= 1;
                    let sem_mode = if force_first_sem {
                        SemaphoreAcquireMode::ForceStep
                    } else {
                        SemaphoreAcquireMode::Yield
                    };
                    if self.send(
                        gpu_va,
                        self.dma_state.method,
                        command,
                        self.dma_state.sub_channel,
                        is_last,
                        sem_mode,
                        &mut force_first_sem,
                        false,
                        ctx,
                    ) {
                        ctx.flush_ubo_dirty();
                        yield_at = Some(index);
                        break;
                    }
                    released = Self::may_release_semaphore(
                        self.dma_state.sub_channel,
                        self.dma_state.method,
                        is_last,
                    );
                    if !self.dma_state.non_incrementing {
                        self.dma_state.method += 1;
                    }
                    if self.dma_state.increment_once {
                        self.dma_state.non_incrementing = true;
                    }
                    self.dma_state.method_count -= 1;
                } else {
                    let mut meth = CompressedMethod {
                        method: command as u32,
                    };
                    let mut method_addr = meth.method_address();

                    let is_burst_start = (ENGINE_METHOD_START..MACRO_METHOD_START)
                        .contains(&method_addr)
                        || (AMPERE_REPORT_SEMAPHORE_START..=AMPERE_REPORT_SEMAPHORE_EXECUTE_METHOD)
                            .contains(&method_addr)
                        || GPFifoClass::can_inline_fifo_packet(meth, self.fifo_class.is_ampere());
                    let is_fast_sub0_macro_start = !self.flush_skips_active
                        && method_addr >= MACRO_METHOD_START
                        && (method_addr & 1) == 0
                        && {
                            let idx = ((method_addr >> 1) & MACRO_INDEX_MASK) as usize;
                            self.fifo_class.try_peek_fast_sub0_hle(idx).is_some()
                                || self.fifo_class.is_inline_non_hle_sub0(idx)
                        };
                    if meth.method_subchannel() == 0 && (is_burst_start || is_fast_sub0_macro_start)
                    {
                        let sub0_t0 = diag_guard.start.map(|_| Instant::now());
                        let burst = ctx.write_subchannel0_packets_with_feed(
                            index,
                            &mut self.fifo_class,
                            !self.flush_skips_active,
                            feed,
                        );
                        if let Some(t0) = sub0_t0 {
                            diag_guard.sub0_ns = diag_guard.sub0_ns.saturating_add(
                                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            );
                        }
                        if burst.advanced_entries != 0 || burst.consumed != index {
                            index = burst.consumed;
                            released = burst.released;
                            if burst.advanced_entries != 0 {
                                force_first_sem = false;
                            }
                            if released {
                                continue;
                            }
                            let (cur_va, cur_cb) = feed.current_words();
                            if index >= cur_cb.len() {
                                break;
                            }
                            // Fall directly through on the stopping packet at `cur_cb[index]`
                            // without re-entering `write_subchannel0_packets_with_feed`.
                            gpu_va = cur_va.wrapping_add((index as u64) * 4);
                            meth = CompressedMethod {
                                method: cur_cb[index] as u32,
                            };
                            method_addr = meth.method_address();
                        }
                    }

                    let (_, command_buffer) = feed.current_words();
                    if self.try_fast_uniform_buffer_update(&meth, command_buffer, index, ctx) {
                        index += meth.method_count() as usize;
                        index += 1;
                        continue;
                    }

                    if method_addr >= MACRO_METHOD_START && (method_addr & 1) == 0 {
                        let complete = match meth.sec_op() {
                            SecOp::ImmdDataMethod => {
                                Some((gpu_va, meth.immd_data(), u64::MAX, &[][..], 1usize))
                            }
                            SecOp::OneInc => {
                                let count = meth.method_count() as usize;
                                if count >= 1 && index + 1 + count <= command_buffer.len() {
                                    Some((
                                        gpu_va.wrapping_add(4),
                                        command_buffer[index + 1],
                                        gpu_va.wrapping_add(8),
                                        &command_buffer[index + 2..index + 1 + count],
                                        1 + count,
                                    ))
                                } else {
                                    None
                                }
                            }
                            SecOp::NonIncMethod => {
                                if meth.method_count() == 1 && index + 2 <= command_buffer.len() {
                                    Some((
                                        gpu_va.wrapping_add(4),
                                        command_buffer[index + 1],
                                        u64::MAX,
                                        &[][..],
                                        2usize,
                                    ))
                                } else {
                                    None
                                }
                            }
                            SecOp::IncMethod => {
                                let count = meth.method_count() as usize;
                                if (count == 1 || count == 2)
                                    && index + 1 + count <= command_buffer.len()
                                {
                                    Some((
                                        gpu_va.wrapping_add(4),
                                        command_buffer[index + 1],
                                        gpu_va.wrapping_add(8),
                                        &command_buffer[index + 2..index + 1 + count],
                                        1 + count,
                                    ))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some((arg0_va, arg0, rest_va, rest_args, advance)) = complete {
                            let macro_index = ((method_addr >> 1) & MACRO_INDEX_MASK) as usize;
                            let sub_channel = meth.method_subchannel();
                            let result = self.fifo_class.mme_start_with_va(
                                macro_index,
                                ctx.capabilities(),
                                ctx.enable_macro_hle(),
                                arg0_va,
                                arg0,
                            );
                            if let MacroStartResult::SkipFlush(count) = result {
                                self.set_flush_skips(count, ctx);
                            }
                            if self.flush_skips_active {
                                self.set_flush_skips(0, ctx);
                            }
                            ctx.execute_macro_slice(
                                sub_channel,
                                macro_index,
                                rest_va,
                                rest_args,
                                &mut self.fifo_class,
                            );
                            ctx.perform_deferred_draws();
                            released =
                                sub_channel != 0 || !self.fifo_class.is_macro_hle(macro_index);
                            index += advance;
                            continue;
                        }
                    }

                    if meth.sec_op() == SecOp::OneInc
                        && method_addr >= MACRO_METHOD_START
                        && (method_addr & 1) == 0
                        && meth.method_count() > 1
                        && index + 2 == command_buffer.len()
                    {
                        let macro_index = ((method_addr >> 1) & MACRO_INDEX_MASK) as usize;
                        let result = self.fifo_class.mme_start_with_va(
                            macro_index,
                            ctx.capabilities(),
                            ctx.enable_macro_hle(),
                            gpu_va.wrapping_add(4),
                            command_buffer[index + 1],
                        );
                        if let MacroStartResult::SkipFlush(count) = result {
                            self.set_flush_skips(count, ctx);
                        }
                        self.dma_state.method = method_addr + 1;
                        self.dma_state.sub_channel = meth.method_subchannel();
                        self.dma_state.method_count = meth.method_count() - 1;
                        self.dma_state.increment_once = false;
                        self.dma_state.non_incrementing = true;
                        index += 2;
                        continue;
                    }

                    match meth.sec_op() {
                        SecOp::IncMethod | SecOp::NonIncMethod | SecOp::OneInc => {
                            self.dma_state.method = method_addr;
                            self.dma_state.sub_channel = meth.method_subchannel();
                            self.dma_state.method_count = meth.method_count();
                            self.dma_state.increment_once = meth.sec_op() == SecOp::OneInc;
                            self.dma_state.non_incrementing = meth.sec_op() == SecOp::NonIncMethod;

                            if self.dma_state.method >= MACRO_METHOD_START
                                && (self.dma_state.method & 1) == 0
                                && self.dma_state.method_count > 0
                                && index + 1 == command_buffer.len()
                            {
                                let macro_index =
                                    ((self.dma_state.method >> 1) & MACRO_INDEX_MASK) as usize;
                                if let MacroStartResult::SkipFlush(count) =
                                    self.fifo_class.peek_macro_skip_flush(
                                        macro_index,
                                        ctx.capabilities(),
                                        ctx.enable_macro_hle(),
                                    )
                                {
                                    self.set_flush_skips(count, ctx);
                                }
                            }
                        }
                        SecOp::ImmdDataMethod => {
                            let sem_mode = if force_first_sem {
                                SemaphoreAcquireMode::ForceStep
                            } else {
                                SemaphoreAcquireMode::Yield
                            };
                            if self.send(
                                gpu_va,
                                method_addr,
                                meth.immd_data(),
                                meth.method_subchannel(),
                                true,
                                sem_mode,
                                &mut force_first_sem,
                                false,
                                ctx,
                            ) {
                                ctx.flush_ubo_dirty();
                                yield_at = Some(index);
                                break;
                            }
                            released = Self::may_release_semaphore(
                                meth.method_subchannel(),
                                method_addr,
                                true,
                            );
                        }
                        _ => {}
                    }
                }

                index += 1;
            }
            if yield_at.is_none() {
                ctx.end_command_buffer();
            }
        }
    }

    /// Batches contiguous engine method bursts on subchannels `0..=4` whose
    /// methods stay entirely within `0x60..0xe00` or the Ampere
    /// report-semaphore window (`0x56..=0x5a`), returning `Some(released)` when
    /// a multi-word slice was dispatched.
    #[inline]
    fn try_write_engine_burst<C: ProcessorContext + ?Sized>(
        &mut self,
        command_buffer: &[i32],
        index: &mut usize,
        allow_ampere_sem: bool,
        ctx: &C,
    ) -> Option<bool> {
        let in_engine_range =
            (ENGINE_METHOD_START..MACRO_METHOD_START).contains(&self.dma_state.method);
        let in_ampere_sem_range = allow_ampere_sem
            && (AMPERE_REPORT_SEMAPHORE_START..=AMPERE_REPORT_SEMAPHORE_EXECUTE_METHOD)
                .contains(&self.dma_state.method);
        if !(0..=4).contains(&self.dma_state.sub_channel)
            || self.dma_state.method_count <= 1
            || !(in_engine_range || in_ampere_sem_range)
        {
            return None;
        }
        let available = (command_buffer.len() - *index) as i32;
        let mut count = self.dma_state.method_count.min(available);
        let limit = if in_ampere_sem_range {
            AMPERE_REPORT_SEMAPHORE_EXECUTE_METHOD + 1
        } else {
            MACRO_METHOD_START
        };
        if !self.dma_state.non_incrementing {
            if self.dma_state.increment_once {
                if self.dma_state.method + 1 >= limit {
                    return None;
                }
            } else {
                count = count.min(limit - self.dma_state.method);
            }
        }
        if count <= 1 {
            return None;
        }
        let slice = &command_buffer[*index..*index + count as usize];
        let released = if self.dma_state.sub_channel == 0 {
            ctx.write_subchannel0_batch(
                self.dma_state.method,
                self.dma_state.non_incrementing,
                self.dma_state.increment_once,
                slice,
                &mut self.fifo_class,
            );
            let end_method = if self.dma_state.non_incrementing {
                self.dma_state.method + 1
            } else if self.dma_state.increment_once {
                self.dma_state.method + 2
            } else {
                self.dma_state.method + count
            };
            let range = self.dma_state.method..end_method;
            range.contains(&REPORT_SEMAPHORE_METHOD)
                || range.contains(&AMPERE_REPORT_SEMAPHORE_EXECUTE_METHOD)
        } else {
            ctx.write_subchannel_batch(
                self.dma_state.sub_channel,
                self.dma_state.method,
                self.dma_state.non_incrementing,
                self.dma_state.increment_once,
                slice,
                &mut self.fifo_class,
            );
            true
        };
        if !self.dma_state.non_incrementing {
            if self.dma_state.increment_once {
                self.dma_state.method += 1;
                self.dma_state.non_incrementing = true;
            } else {
                self.dma_state.method += count;
            }
        }
        self.dma_state.method_count -= count;
        *index += count as usize;
        Some(released)
    }

    fn process_inner<C: ProcessorContext + ?Sized>(
        &mut self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        ctx: &C,
        default_sem_mode: SemaphoreAcquireMode,
        mut force_first_sem: bool,
    ) -> Option<usize> {
        static PB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let pb_trace = *PB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_PB_TRACE").is_some());
        let mut diag_guard = OuterGpfifoDiagGuard::start();
        let can_yield = default_sem_mode == SemaphoreAcquireMode::Yield;
        // Whether the previous command may have released a semaphore.
        let mut released = false;
        let mut index = 0;
        while index < command_buffer.len() {
            if released && can_yield && blocked_acquire_ready() {
                ctx.flush_ubo_dirty();
                report_yield(YieldReason::Released);
                return Some(index);
            }
            released = false;

            let command = command_buffer[index];
            // Wrapping: C# computes `baseGpuVa + index * 4` unchecked, and host
            // command buffers use the `u64::MAX` sentinel base (never a real
            // address), which would overflow a checked add in debug builds.
            let gpu_va = base_gpu_va.wrapping_add((index as u64) * 4);

            if self.dma_state.method_count != 0 {
                if self.try_fast_i2m_buffer_update(command_buffer, &mut index, ctx) {
                    index += 1;
                    continue;
                }

                if let Some(burst_released) =
                    self.try_write_engine_burst(command_buffer, &mut index, !pb_trace, ctx)
                {
                    released = burst_released;
                    continue;
                }

                // Complete or queue a split macro's trailing argument words in
                // one go. When all remaining arguments reside contiguously in
                // `command_buffer` (the common NVN2 indirect-draw split across
                // Entry N -> Entry N+1), dispatch directly as a zero-copy slice
                // without staging through `VecDeque<FifoWord>` or `send`.
                if self.dma_state.non_incrementing
                    && self.dma_state.method >= MACRO_METHOD_START
                    && (self.dma_state.method & 1) != 0
                {
                    let macro_index = ((self.dma_state.method >> 1) & MACRO_INDEX_MASK) as usize;
                    let rem = self.dma_state.method_count as usize;
                    let available = command_buffer.len() - index;
                    if !pb_trace
                        && rem >= 1
                        && available >= rem
                        && self.fifo_class.is_macro_pending(macro_index)
                    {
                        let sub_channel = self.dma_state.sub_channel;
                        self.dma_state.method_count = 0;
                        if self.flush_skips_active {
                            self.set_flush_skips(0, ctx);
                        }
                        let rest_args = &command_buffer[index..index + rem];
                        let tail_idx = index + rem;
                        if sub_channel == 0 {
                            let split_t0 = diag_guard.start.map(|_| Instant::now());
                            let burst = ctx.execute_pending_sub0_macro_and_continue(
                                macro_index,
                                gpu_va,
                                rest_args,
                                base_gpu_va.wrapping_add((tail_idx as u64) * 4),
                                &command_buffer[tail_idx..],
                                &mut self.fifo_class,
                                !self.flush_skips_active,
                            );
                            if let Some(t0) = split_t0 {
                                let elapsed =
                                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                                diag_guard.sub0_ns = diag_guard.sub0_ns.saturating_add(elapsed);
                                sub0_diag::record_split_macro_fast_weighted(1, elapsed);
                            }
                            released = if burst.consumed != 0 {
                                burst.released
                            } else {
                                !self.fifo_class.is_macro_hle(macro_index)
                            };
                            index = tail_idx + burst.consumed;
                        } else {
                            ctx.execute_macro_slice(
                                sub_channel,
                                macro_index,
                                gpu_va,
                                rest_args,
                                &mut self.fifo_class,
                            );
                            ctx.perform_deferred_draws();
                            released = true;
                            index = tail_idx;
                        }
                        continue;
                    }
                    if self.dma_state.method_count > 1 {
                        let count = (rem - 1).min(available);
                        self.fifo_class.mme_push_arguments(
                            macro_index,
                            gpu_va,
                            &command_buffer[index..index + count],
                        );
                        self.dma_state.method_count -= count as i32;
                        index += count;
                        continue;
                    }
                }

                let is_last = self.dma_state.method_count <= 1;
                let sem_mode = if force_first_sem {
                    SemaphoreAcquireMode::ForceStep
                } else {
                    default_sem_mode
                };
                if self.send(
                    gpu_va,
                    self.dma_state.method,
                    command,
                    self.dma_state.sub_channel,
                    is_last,
                    sem_mode,
                    &mut force_first_sem,
                    pb_trace,
                    ctx,
                ) {
                    ctx.flush_ubo_dirty();
                    return Some(index);
                }
                released = Self::may_release_semaphore(
                    self.dma_state.sub_channel,
                    self.dma_state.method,
                    is_last,
                );

                if !self.dma_state.non_incrementing {
                    self.dma_state.method += 1;
                }

                if self.dma_state.increment_once {
                    self.dma_state.non_incrementing = true;
                }

                self.dma_state.method_count -= 1;
            } else {
                let meth = CompressedMethod {
                    method: command as u32,
                };
                let method_addr = meth.method_address();

                let is_burst_start = (ENGINE_METHOD_START..MACRO_METHOD_START)
                    .contains(&method_addr)
                    || (!pb_trace
                        && ((AMPERE_REPORT_SEMAPHORE_START
                            ..=AMPERE_REPORT_SEMAPHORE_EXECUTE_METHOD)
                            .contains(&method_addr)
                            || GPFifoClass::can_inline_fifo_packet(
                                meth,
                                self.fifo_class.is_ampere(),
                            )));
                let is_fast_sub0_macro_start = !pb_trace
                    && !self.flush_skips_active
                    && method_addr >= MACRO_METHOD_START
                    && (method_addr & 1) == 0
                    && {
                        let idx = ((method_addr >> 1) & MACRO_INDEX_MASK) as usize;
                        self.fifo_class.try_peek_fast_sub0_hle(idx).is_some()
                            || self.fifo_class.is_inline_non_hle_sub0(idx)
                    };
                if meth.method_subchannel() == 0 && (is_burst_start || is_fast_sub0_macro_start) {
                    let mut words = &command_buffer[index..];
                    if pb_trace {
                        // The next packet may have to be traced.
                        let is_immediate = meth.sec_op() == SecOp::ImmdDataMethod;
                        let count = if is_immediate { 0 } else { meth.method_count() };
                        words = &words[..words.len().min(1 + count as usize)];
                    }
                    let sub0_t0 = diag_guard.start.map(|_| Instant::now());
                    let burst = ctx.write_subchannel0_packets_with_va(
                        gpu_va,
                        words,
                        &mut self.fifo_class,
                        !self.flush_skips_active,
                    );
                    if let Some(t0) = sub0_t0 {
                        diag_guard.sub0_ns = diag_guard.sub0_ns.saturating_add(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        );
                    }
                    if burst.consumed != 0 {
                        index += burst.consumed;
                        released = burst.released;
                        continue;
                    }
                }

                if self.try_fast_uniform_buffer_update(&meth, command_buffer, index, ctx) {
                    index += meth.method_count() as usize;
                    index += 1;
                    continue;
                }

                // Fast path for complete self-contained macro invocations
                // (`Immd`, `OneInc`, `NonInc(1)`, `Inc(1..=2)` at an even macro
                // method address): bypass DMA state machine setup/teardown and
                // pass trailing arguments as a zero-copy slice into `command_buffer`.
                if method_addr >= MACRO_METHOD_START && (method_addr & 1) == 0 && !pb_trace {
                    let complete = match meth.sec_op() {
                        SecOp::ImmdDataMethod => {
                            Some((gpu_va, meth.immd_data(), u64::MAX, &[][..], 1usize))
                        }
                        SecOp::OneInc => {
                            let count = meth.method_count() as usize;
                            if count >= 1 && index + 1 + count <= command_buffer.len() {
                                Some((
                                    gpu_va.wrapping_add(4),
                                    command_buffer[index + 1],
                                    gpu_va.wrapping_add(8),
                                    &command_buffer[index + 2..index + 1 + count],
                                    1 + count,
                                ))
                            } else {
                                None
                            }
                        }
                        SecOp::NonIncMethod => {
                            if meth.method_count() == 1 && index + 2 <= command_buffer.len() {
                                Some((
                                    gpu_va.wrapping_add(4),
                                    command_buffer[index + 1],
                                    u64::MAX,
                                    &[][..],
                                    2usize,
                                ))
                            } else {
                                None
                            }
                        }
                        SecOp::IncMethod => {
                            let count = meth.method_count() as usize;
                            if (count == 1 || count == 2)
                                && index + 1 + count <= command_buffer.len()
                            {
                                Some((
                                    gpu_va.wrapping_add(4),
                                    command_buffer[index + 1],
                                    gpu_va.wrapping_add(8),
                                    &command_buffer[index + 2..index + 1 + count],
                                    1 + count,
                                ))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some((arg0_va, arg0, rest_va, rest_args, advance)) = complete {
                        let macro_index = ((method_addr >> 1) & MACRO_INDEX_MASK) as usize;
                        let sub_channel = meth.method_subchannel();
                        let result = self.fifo_class.mme_start_with_va(
                            macro_index,
                            ctx.capabilities(),
                            ctx.enable_macro_hle(),
                            arg0_va,
                            arg0,
                        );
                        if let MacroStartResult::SkipFlush(count) = result {
                            self.set_flush_skips(count, ctx);
                        }
                        if self.flush_skips_active {
                            self.set_flush_skips(0, ctx);
                        }
                        ctx.execute_macro_slice(
                            sub_channel,
                            macro_index,
                            rest_va,
                            rest_args,
                            &mut self.fifo_class,
                        );
                        ctx.perform_deferred_draws();
                        released = sub_channel != 0 || !self.fifo_class.is_macro_hle(macro_index);
                        index += advance;
                        continue;
                    }
                }

                // Fast path for a split `OneInc` macro header + `arg0` at the
                // end of a GPFIFO entry (the exact NVN2 `DrawElementsIndirect`
                // layout: `[OneInc(slot, 6), topology]` followed by the 5-word
                // indirect buffer in Entry N+1).
                if !pb_trace
                    && meth.sec_op() == SecOp::OneInc
                    && method_addr >= MACRO_METHOD_START
                    && (method_addr & 1) == 0
                    && meth.method_count() > 1
                    && index + 2 == command_buffer.len()
                {
                    let macro_index = ((method_addr >> 1) & MACRO_INDEX_MASK) as usize;
                    let result = self.fifo_class.mme_start_with_va(
                        macro_index,
                        ctx.capabilities(),
                        ctx.enable_macro_hle(),
                        gpu_va.wrapping_add(4),
                        command_buffer[index + 1],
                    );
                    if let MacroStartResult::SkipFlush(count) = result {
                        self.set_flush_skips(count, ctx);
                    }
                    self.dma_state.method = method_addr + 1;
                    self.dma_state.sub_channel = meth.method_subchannel();
                    self.dma_state.method_count = meth.method_count() - 1;
                    self.dma_state.increment_once = false;
                    self.dma_state.non_incrementing = true;
                    index += 2;
                    continue;
                }

                match meth.sec_op() {
                    SecOp::IncMethod | SecOp::NonIncMethod | SecOp::OneInc => {
                        self.dma_state.method = method_addr;
                        self.dma_state.sub_channel = meth.method_subchannel();
                        self.dma_state.method_count = meth.method_count();
                        self.dma_state.increment_once = meth.sec_op() == SecOp::OneInc;
                        self.dma_state.non_incrementing = meth.sec_op() == SecOp::NonIncMethod;

                        // If this method header starts a macro at the very end
                        // of the current GPFIFO entry and its argument words
                        // live in the next entry (e.g. NVN2 `slot=0x3a`
                        // `SetComputeIndirectGrid` reading a 12-byte GPU-written
                        // dispatch grid), arm `SkipFlush` before the next entry
                        // is read so we never stall on `wait_sync`.
                        if self.dma_state.method >= MACRO_METHOD_START
                            && (self.dma_state.method & 1) == 0
                            && self.dma_state.method_count > 0
                            && index + 1 == command_buffer.len()
                        {
                            let macro_index =
                                ((self.dma_state.method >> 1) & MACRO_INDEX_MASK) as usize;
                            if let MacroStartResult::SkipFlush(count) =
                                self.fifo_class.peek_macro_skip_flush(
                                    macro_index,
                                    ctx.capabilities(),
                                    ctx.enable_macro_hle(),
                                )
                            {
                                self.set_flush_skips(count, ctx);
                            }
                        }
                    }
                    SecOp::ImmdDataMethod => {
                        let sem_mode = if force_first_sem {
                            SemaphoreAcquireMode::ForceStep
                        } else {
                            default_sem_mode
                        };
                        if self.send(
                            gpu_va,
                            method_addr,
                            meth.immd_data(),
                            meth.method_subchannel(),
                            true,
                            sem_mode,
                            &mut force_first_sem,
                            pb_trace,
                            ctx,
                        ) {
                            ctx.flush_ubo_dirty();
                            return Some(index);
                        }
                        released = Self::may_release_semaphore(
                            meth.method_subchannel(),
                            method_addr,
                            true,
                        );
                    }
                    _ => {}
                }
            }

            index += 1;
        }

        ctx.end_command_buffer();
        None
    }

    /// Whether writing `method` may have released a semaphore. That is only ruled
    /// out for what is common: other 3D class registers and macro arguments.
    #[inline]
    const fn may_release_semaphore(sub_channel: i32, method: i32, is_last_call: bool) -> bool {
        if method >= MACRO_METHOD_START {
            is_last_call
        } else {
            sub_channel != 0 || method < ENGINE_METHOD_START || method == REPORT_SEMAPHORE_METHOD
        }
    }

    /// Tries to perform a fast Inline-to-Memory data update.
    ///
    /// If the current method is `LoadInlineData` and non-incrementing on
    /// subchannel 0-2, bulk-copies the remaining method data at once.
    #[inline]
    fn try_fast_i2m_buffer_update<C: ProcessorContext + ?Sized>(
        &mut self,
        command_buffer: &[i32],
        index: &mut usize,
        ctx: &C,
    ) -> bool {
        if self.dma_state.method == LOAD_INLINE_DATA_METHOD_OFFSET
            && self.dma_state.non_incrementing
            && self.dma_state.sub_channel <= 2
        {
            let available_count = (command_buffer.len() - *index) as i32;
            let consume_count = self.dma_state.method_count.min(available_count) as usize;
            let data = &command_buffer[*index..*index + consume_count];

            ctx.load_inline_data(self.dma_state.sub_channel, data);

            *index += consume_count - 1;
            self.dma_state.method_count -= consume_count as i32;

            return true;
        }

        false
    }

    /// Tries to perform a fast constant buffer data update.
    ///
    /// Matches subchannel-0 `NonIncMethod`, `IncMethod`, and `OneInc` bursts
    /// whose target words lie wholly within the 16-word `UniformBufferUpdateData`
    /// alias window (`0x8e4..0x8f4`), copying all data words in one bulk call.
    #[inline]
    fn try_fast_uniform_buffer_update<C: ProcessorContext + ?Sized>(
        &self,
        meth: &CompressedMethod,
        command_buffer: &[i32],
        offset: usize,
        ctx: &C,
    ) -> bool {
        let available_count = (command_buffer.len() - offset) as i32;
        let addr = meth.method_address();
        let count = meth.method_count();

        if meth.method_subchannel() == 0
            && count > 0
            && count < available_count
            && (UNIFORM_BUFFER_UPDATE_DATA_METHOD_OFFSET..UNIFORM_BUFFER_UPDATE_DATA_METHOD_END)
                .contains(&addr)
        {
            let fast = match meth.sec_op() {
                SecOp::NonIncMethod => true,
                SecOp::IncMethod => addr + count <= UNIFORM_BUFFER_UPDATE_DATA_METHOD_END,
                SecOp::OneInc => count == 1 || addr + 1 < UNIFORM_BUFFER_UPDATE_DATA_METHOD_END,
                _ => false,
            };
            if fast {
                let data = &command_buffer[offset + 1..offset + 1 + count as usize];
                ctx.constant_buffer_update(data);
                return true;
            }
        }

        false
    }

    /// Dispatches a single method write to the appropriate handler.
    ///
    /// Returns `true` if a FIFO semaphore acquire or syncpoint wait blocked and
    /// the caller should yield without advancing past this command word.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn send<C: ProcessorContext + ?Sized>(
        &mut self,
        gpu_va: u64,
        offset: i32,
        argument: i32,
        sub_channel: i32,
        is_last_call: bool,
        sem_mode: SemaphoreAcquireMode,
        force_first_sem: &mut bool,
        pb_trace: bool,
        ctx: &C,
    ) -> bool {
        if pb_trace && !(ENGINE_METHOD_START..MACRO_METHOD_START).contains(&offset) {
            eprintln!(
                "[gpu-meth] sub={sub_channel} off={offset:#x} (byte={:#x}) arg={:#010x} last={is_last_call}",
                offset * 4,
                argument as u32
            );
        }
        if (0x56..=0x5a).contains(&offset) {
            // Ampere 3D/Compute `SET_REPORT_SEMAPHORE_*` / `REPORT_SEMAPHORE_EXECUTE`
            // (`0x0158..=0x0168`) belongs to the bound engine subchannel rather than
            // the GPFIFO class (`GpFifoClassState` ends at `0x0124`).
            ctx.write_subchannel(sub_channel, offset * 4, argument, &mut self.fifo_class);
        } else if offset < ENGINE_METHOD_START {
            // FIFO class registers.
            let byte_offset = offset * 4;
            let released = self
                .fifo_class
                .released_memory_semaphore(byte_offset, argument);
            if released.is_some() {
                ctx.create_host_sync_if_needed(HostSyncFlags::NONE);
            }
            let mut action = self.fifo_class.write_with_sem_mode(
                byte_offset,
                argument,
                Some(ctx.memory_manager()),
                ctx.get_timestamp(),
                sem_mode,
            );
            if let FifoRegisterAction::SemaphoreBlocked(wait) = action {
                // The GPU may have written the value without guest memory having
                // it yet. Getting it may take a while, and accessing this makes
                // the context let go of the caches it shares with other threads.
                ctx.synchronization();
                if !wait.is_satisfied_by_gpu_write(ctx.memory_manager()) {
                    report_yield(YieldReason::Blocked(wait));
                    return true;
                }
                action = FifoRegisterAction::Semaphored;
            }
            if matches!(action, FifoRegisterAction::Semaphored) {
                if let Some(gpu_va) = released {
                    let payload = self.released_payload(byte_offset, gpu_va, ctx.memory_manager());
                    ctx.note_semaphore_release(gpu_va, payload);
                } else {
                    match self.acquired_semaphore(byte_offset) {
                        Some((gpu_va, payload)) if sem_mode != SemaphoreAcquireMode::ForceStep => {
                            ctx.note_semaphore_acquire(gpu_va, payload);
                        }
                        // If it was stepped past, there is no telling what is missing.
                        _ => ctx.note_cpu_sync(),
                    }
                }
                *force_first_sem = false;
            }
            if let FifoRegisterAction::Syncpointb(SyncpointbAction::Wait { id, threshold }) = action
            {
                if sem_mode == SemaphoreAcquireMode::BlockingWait {
                    ctx.synchronization()
                        .wait_on_syncpoint(id, threshold, Duration::MAX);
                } else if self.yield_on_syncpoint(id, threshold, ctx) {
                    return true;
                }
                if ctx.synchronization().is_syncpoint_reached(id, threshold) {
                    ctx.note_syncpoint_wait(id);
                } else {
                    // Resumed after a timeout, so there is no telling what is missing.
                    ctx.note_cpu_sync();
                }
                // This is what the channel was blocked on, not a semaphore.
                *force_first_sem = false;
            }
            self.handle_fifo_action(action, ctx);
        } else if offset < MACRO_METHOD_START {
            // Engine subchannel register write.
            ctx.write_subchannel(sub_channel, offset * 4, argument, &mut self.fifo_class);
        } else {
            // Macro execution.
            let macro_index = ((offset >> 1) & MACRO_INDEX_MASK) as usize;

            if (offset & 1) != 0 {
                self.fifo_class
                    .mme_push_argument(macro_index, gpu_va, argument);
            } else {
                let result = self.fifo_class.mme_start_with_va(
                    macro_index,
                    ctx.capabilities(),
                    ctx.enable_macro_hle(),
                    gpu_va,
                    argument,
                );
                if let MacroStartResult::SkipFlush(count) = result {
                    self.set_flush_skips(count, ctx);
                }
            }

            if is_last_call {
                if self.flush_skips_active {
                    self.set_flush_skips(0, ctx);
                }
                ctx.execute_macro(sub_channel, macro_index, &mut self.fifo_class);
                ctx.perform_deferred_draws();
            }
        }
        false
    }

    /// What the write to the register at `byte_offset` that was just made released the
    /// semaphore at `gpu_va` with, or `None` if it did not write any.
    ///
    /// Only the semaphore itself tells what a reduction made of it. This has to be called
    /// right after that, before anyone else gets to write something there.
    fn released_payload(
        &self,
        byte_offset: i32,
        gpu_va: u64,
        memory: &MemoryManager,
    ) -> Option<u64> {
        let reg = |offset| u64::from(self.fifo_class.read(offset) as u32);
        let reduced = |is_64bit: bool| {
            memory.is_mapped(gpu_va).then(|| {
                // SAFETY: The semaphore is mapped, and any bit pattern is a valid integer.
                unsafe {
                    if is_64bit {
                        memory.read_val::<u64>(gpu_va, false)
                    } else {
                        u64::from(memory.read_val::<u32>(gpu_va, false))
                    }
                }
            })
        };
        match byte_offset {
            semaphore_regs::SEMAPHORED if reg(byte_offset) & 0x1F == 2 => {
                Some(reg(semaphore_regs::SEMAPHOREC))
            }
            semaphore_regs::SEMAPHORED if reg(byte_offset) & 0x1F == 16 => reduced(false),
            semaphore_regs::SEM_EXECUTE if reg(byte_offset) & 0x7 == 1 => {
                let is_64bit = (reg(byte_offset) >> 24) & 1 != 0;
                let upper = if is_64bit {
                    reg(semaphore_regs::SEM_PAYLOAD_HI) << 32
                } else {
                    0
                };
                Some(upper | reg(semaphore_regs::SEM_PAYLOAD_LO))
            }
            semaphore_regs::SEM_EXECUTE if reg(byte_offset) & 0x7 == 6 => {
                reduced((reg(byte_offset) >> 24) & 1 != 0)
            }
            _ => None,
        }
    }

    /// GPU VA and payload (the lower half, if it has 64 bits) of the semaphore that the
    /// write to the register at `byte_offset` that was just made acquired, if any.
    fn acquired_semaphore(&self, byte_offset: i32) -> Option<(u64, u32)> {
        let reg = |offset| self.fifo_class.read(offset) as u32;
        let (upper, lower, payload) = match byte_offset {
            semaphore_regs::SEMAPHORED if matches!(reg(byte_offset) & 0x1F, 1 | 4 | 8) => (
                reg(semaphore_regs::SEMAPHOREA) & 0xFF,
                reg(semaphore_regs::SEMAPHOREB),
                reg(semaphore_regs::SEMAPHOREC),
            ),
            semaphore_regs::SEM_EXECUTE if matches!(reg(byte_offset) & 0x7, 0 | 2..=5) => (
                reg(semaphore_regs::SEM_ADDR_HI) & 0x1_FFFF,
                reg(semaphore_regs::SEM_ADDR_LO),
                reg(semaphore_regs::SEM_PAYLOAD_LO),
            ),
            _ => return None,
        };
        let gpu_va = (u64::from(upper) << 32) | u64::from(lower & !3);
        Some((gpu_va, payload))
    }

    /// Handles the action returned by a FIFO class register write.
    fn handle_fifo_action<C: ProcessorContext + ?Sized>(
        &mut self,
        action: FifoRegisterAction,
        ctx: &C,
    ) {
        match action {
            FifoRegisterAction::Syncpointb(sp) => match sp {
                SyncpointbAction::Increment { id } => {
                    ctx.refresh_modified_textures();
                    ctx.create_host_sync_if_needed(syncpoint_sync_flags());
                    ctx.increment_syncpoint(id);
                }
                // The wait is over by the time this is called; guest CPU writes
                // preceding the syncpoint release may now be visible.
                SyncpointbAction::Wait { .. } => {
                    ctx.advance_sequence();
                }
                SyncpointbAction::None => {}
            },
            FifoRegisterAction::WaitForIdle => {
                ctx.perform_deferred_draws();
                ctx.pipeline_barrier();
            }
            FifoRegisterAction::SetReference => {
                ctx.pipeline_command_buffer_barrier();
                // The guest asks for everything before this to be flushed, unlike
                // with a syncpoint increment.
                ctx.create_host_sync_if_needed(HostSyncFlags::STRICT);
            }
            FifoRegisterAction::SetMmeShadowRamControl(control) => {
                ctx.set_shadow_ram_control(control);
            }
            FifoRegisterAction::SetAmpereMode(enabled) => {
                ctx.set_ampere_mode(enabled);
            }
            FifoRegisterAction::Semaphored
            | FifoRegisterAction::SemaphoreBlocked(_)
            | FifoRegisterAction::None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::PteKind;
    use crate::memory::memory_manager::PhysicalMemoryOps;
    use parking_lot::Mutex;
    use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

    // ------------------------------------------------------------------
    // Recording mock context
    // ------------------------------------------------------------------

    /// Recorded engine write.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct EngineWrite {
        subchannel: i32,
        byte_offset: i32,
        argument: i32,
    }

    /// Recorded inline data load.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct InlineDataLoad {
        subchannel: i32,
        data: Vec<i32>,
    }

    /// Physical memory mock with backing storage.
    struct TestPhysicalMem {
        data: Mutex<Vec<u8>>,
    }

    impl TestPhysicalMem {
        fn new(size: usize) -> Self {
            Self {
                data: Mutex::new(vec![0u8; size]),
            }
        }
    }

    impl PhysicalMemoryOps for TestPhysicalMem {
        fn read(&self, pa: u64, data: &mut [u8]) {
            let mem = self.data.lock();
            let s = pa as usize;
            let e = s + data.len();
            if e <= mem.len() {
                data.copy_from_slice(&mem[s..e]);
            } else {
                data.fill(0);
            }
        }
        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            self.read(pa, data);
        }
        fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let mut buf = vec![0u8; size];
            self.read(pa, &mut buf);
            buf
        }
        fn write(&self, pa: u64, data: &[u8]) {
            let mut mem = self.data.lock();
            let s = pa as usize;
            let e = s + data.len();
            if e <= mem.len() {
                mem[s..e].copy_from_slice(data);
            }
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

    /// Recording mock for `ProcessorContext`.
    struct MockContext {
        mm: MemoryManager,
        sync: SynchronizationManager,
        caps: Capabilities,
        engine_writes: Mutex<Vec<EngineWrite>>,
        inline_loads: Mutex<Vec<InlineDataLoad>>,
        ubo_updates: Mutex<Vec<Vec<i32>>>,
        flush_ubo_count: AtomicU32,
        deferred_draws_count: AtomicU32,
        shadow_ram_control: AtomicI32,
        flush_skips: AtomicI32,
        macro_calls: Mutex<Vec<(i32, usize)>>,
        advance_count: AtomicU32,
        barrier_count: AtomicU32,
        cmd_barrier_count: AtomicU32,
        host_sync_count: AtomicU32,
        host_sync_flags: Mutex<Vec<HostSyncFlags>>,
        refresh_tex_count: AtomicU32,
        cpu_sync_count: AtomicU32,
        semaphore_releases: Mutex<Vec<(u64, Option<u64>)>>,
        semaphore_acquires: Mutex<Vec<(u64, u32)>>,
    }

    impl MockContext {
        fn new() -> Self {
            let phys = Box::new(TestPhysicalMem::new(0x10000));
            let mm = MemoryManager::new(phys);
            mm.map(0, 0x1000, 0x10000, PteKind::Pitch);
            Self {
                mm,
                sync: SynchronizationManager::new(),
                caps: Capabilities::default(),
                engine_writes: Mutex::new(Vec::new()),
                inline_loads: Mutex::new(Vec::new()),
                ubo_updates: Mutex::new(Vec::new()),
                flush_ubo_count: AtomicU32::new(0),
                deferred_draws_count: AtomicU32::new(0),
                shadow_ram_control: AtomicI32::new(0),
                flush_skips: AtomicI32::new(0),
                macro_calls: Mutex::new(Vec::new()),
                advance_count: AtomicU32::new(0),
                barrier_count: AtomicU32::new(0),
                cmd_barrier_count: AtomicU32::new(0),
                host_sync_count: AtomicU32::new(0),
                host_sync_flags: Mutex::new(Vec::new()),
                refresh_tex_count: AtomicU32::new(0),
                cpu_sync_count: AtomicU32::new(0),
                semaphore_releases: Mutex::new(Vec::new()),
                semaphore_acquires: Mutex::new(Vec::new()),
            }
        }
    }

    impl ProcessorContext for MockContext {
        fn memory_manager(&self) -> &MemoryManager {
            &self.mm
        }
        fn get_timestamp(&self) -> u64 {
            0
        }
        fn capabilities(&self) -> &Capabilities {
            &self.caps
        }
        fn enable_macro_hle(&self) -> bool {
            false
        }
        fn synchronization(&self) -> &SynchronizationManager {
            &self.sync
        }
        fn create_host_sync_if_needed(&self, flags: HostSyncFlags) {
            self.host_sync_flags.lock().push(flags);
            self.host_sync_count.fetch_add(1, Ordering::SeqCst);
        }
        fn advance_sequence(&self) {
            self.advance_count.fetch_add(1, Ordering::SeqCst);
        }
        fn pipeline_barrier(&self) {
            self.barrier_count.fetch_add(1, Ordering::SeqCst);
        }
        fn pipeline_command_buffer_barrier(&self) {
            self.cmd_barrier_count.fetch_add(1, Ordering::SeqCst);
        }
        fn refresh_modified_textures(&self) {
            self.refresh_tex_count.fetch_add(1, Ordering::SeqCst);
        }
        fn note_cpu_sync(&self) {
            self.cpu_sync_count.fetch_add(1, Ordering::SeqCst);
        }
        fn note_semaphore_release(&self, gpu_va: u64, payload: Option<u64>) {
            self.semaphore_releases.lock().push((gpu_va, payload));
        }
        fn note_semaphore_acquire(&self, gpu_va: u64, payload: u32) {
            self.semaphore_acquires.lock().push((gpu_va, payload));
        }
        fn set_flush_skips(&self, count: i32) {
            self.flush_skips.store(count, Ordering::SeqCst);
        }
        fn write_subchannel(
            &self,
            subchannel: i32,
            byte_offset: i32,
            argument: i32,
            _fifo_class: &mut GPFifoClass,
        ) {
            self.engine_writes.lock().push(EngineWrite {
                subchannel,
                byte_offset,
                argument,
            });
        }
        fn load_inline_data(&self, subchannel: i32, data: &[i32]) {
            self.inline_loads.lock().push(InlineDataLoad {
                subchannel,
                data: data.to_vec(),
            });
        }
        fn constant_buffer_update(&self, data: &[i32]) {
            self.ubo_updates.lock().push(data.to_vec());
        }
        fn flush_ubo_dirty(&self) {
            self.flush_ubo_count.fetch_add(1, Ordering::SeqCst);
        }
        fn perform_deferred_draws(&self) {
            self.deferred_draws_count.fetch_add(1, Ordering::SeqCst);
        }
        fn set_shadow_ram_control(&self, control: i32) {
            self.shadow_ram_control.store(control, Ordering::SeqCst);
        }
        fn force_all_dirty(&self) {}
        fn execute_macro(
            &self,
            subchannel: i32,
            macro_index: usize,
            _fifo_class: &mut GPFifoClass,
        ) {
            self.macro_calls.lock().push((subchannel, macro_index));
        }
    }

    // ------------------------------------------------------------------
    // Helper to build compressed method words
    // ------------------------------------------------------------------

    /// Build an `IncMethod` compressed word.
    fn inc_method(subchannel: i32, method_addr: i32, count: i32) -> i32 {
        let sec_op = SecOp::IncMethod as u32;
        let word = (method_addr as u32 & 0xFFF)
            | ((subchannel as u32 & 0x7) << 13)
            | ((count as u32 & 0x1FFF) << 16)
            | (sec_op << 29);
        word as i32
    }

    /// Build a `NonIncMethod` compressed word.
    fn non_inc_method(subchannel: i32, method_addr: i32, count: i32) -> i32 {
        let sec_op = SecOp::NonIncMethod as u32;
        let word = (method_addr as u32 & 0xFFF)
            | ((subchannel as u32 & 0x7) << 13)
            | ((count as u32 & 0x1FFF) << 16)
            | (sec_op << 29);
        word as i32
    }

    /// Build a `OneInc` compressed word.
    fn one_inc_method(subchannel: i32, method_addr: i32, count: i32) -> i32 {
        let sec_op = SecOp::OneInc as u32;
        let word = (method_addr as u32 & 0xFFF)
            | ((subchannel as u32 & 0x7) << 13)
            | ((count as u32 & 0x1FFF) << 16)
            | (sec_op << 29);
        word as i32
    }

    /// Build an `ImmdDataMethod` compressed word.
    fn immd_data_method(subchannel: i32, method_addr: i32, immd: i32) -> i32 {
        let sec_op = SecOp::ImmdDataMethod as u32;
        let word = (method_addr as u32 & 0xFFF)
            | ((subchannel as u32 & 0x7) << 13)
            | ((immd as u32 & 0x1FFF) << 16)
            | (sec_op << 29);
        word as i32
    }

    // ------------------------------------------------------------------
    // Tests
    // ------------------------------------------------------------------

    /// Waits for syncpoint 5 to reach 1, then writes to an engine.
    fn syncpoint_wait_commands() -> Vec<i32> {
        vec![
            inc_method(0, 0x70 / 4, 2),
            1,      // SyncpointA: threshold
            5 << 8, // SyncpointB: wait on syncpoint 5
            inc_method(0, 0x100, 1),
            0xAABB,
        ]
    }

    #[test]
    fn syncpoint_wait_yields_until_reached() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();
        let commands = syncpoint_wait_commands();

        // Forcing steps past semaphores only.
        let resume = proc.process_yieldable(0, &commands, &ctx, true);
        assert_eq!(resume, Some(2), "resumes at the SyncpointB argument");
        assert!(proc.is_waiting_on_syncpoint(&ctx.sync));
        assert_eq!(
            proc.process_yieldable(0, &commands[2..], &ctx, true),
            Some(0)
        );
        assert!(ctx.engine_writes.lock().is_empty());
        assert_eq!(ctx.advance_count.load(Ordering::SeqCst), 0);
        assert_eq!(ctx.cpu_sync_count.load(Ordering::SeqCst), 0);

        ctx.sync.increment_syncpoint(5);
        assert!(!proc.is_waiting_on_syncpoint(&ctx.sync));
        assert_eq!(proc.process_yieldable(0, &commands[2..], &ctx, false), None);
        assert_eq!(ctx.engine_writes.lock().len(), 1);
        assert_eq!(ctx.advance_count.load(Ordering::SeqCst), 1);
        assert_eq!(ctx.cpu_sync_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn semaphore_acquire_is_noted_once_it_succeeds() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();
        let commands = [
            inc_method(0, 0x10 / 4, 4),
            0,      // SemaphoreA: address high
            0x2000, // SemaphoreB: address low
            7,      // SemaphoreC: payload
            1,      // SemaphoreD: acquire
        ];

        let resume = proc.process_yieldable(0, &commands, &ctx, false);
        assert_eq!(resume, Some(4), "resumes at the SemaphoreD argument");
        assert!(ctx.semaphore_acquires.lock().is_empty());

        // SAFETY: The address is mapped by `MockContext`.
        unsafe { ctx.mm.write_val(0x2000, 7i32) };
        assert_eq!(proc.process_yieldable(0, &commands[4..], &ctx, false), None);
        assert_eq!(*ctx.semaphore_acquires.lock(), [(0x2000, 7)]);

        // Ampere, for anything up to 7, with a payload of 64 bits.
        // SAFETY: The address is mapped by `MockContext`.
        unsafe { ctx.mm.write_val(0x2010, (1u64 << 32) | 9) };
        let operation = 2 | (1 << 24);
        let commands = [inc_method(0, 0x5C / 4, 5), 0x2010, 0, 7, 1, operation];
        assert_eq!(proc.process_yieldable(0, &commands, &ctx, false), None);
        assert_eq!(ctx.semaphore_acquires.lock()[1..], [(0x2010, 7)]);
        assert_eq!(ctx.cpu_sync_count.load(Ordering::SeqCst), 0);
    }

    /// Whoever was to release it did not, so it could have been anyone.
    #[test]
    fn stepping_past_a_semaphore_notes_cpu_sync() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();
        let commands = [inc_method(0, 0x10 / 4, 4), 0, 0x2000, 7, 1];
        assert_eq!(proc.process_yieldable(0, &commands, &ctx, true), None);
        assert!(ctx.semaphore_acquires.lock().is_empty());
        assert_eq!(ctx.cpu_sync_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn semaphore_release_does_not_note_cpu_sync() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();
        // Release, and a reduction that adds to it.
        for (operation, value) in [(2, 7), (16 | (5 << 27), 14)] {
            let commands = [inc_method(0, 0x10 / 4, 4), 0, 0x2000, 7, operation];
            assert_eq!(proc.process_yieldable(0, &commands, &ctx, false), None);
            // SAFETY: The address is mapped by `MockContext`.
            assert_eq!(unsafe { ctx.mm.read_val::<i32>(0x2000, false) }, value);
        }
        // Ampere release.
        let commands = [inc_method(0, 0x5C / 4, 5), 0x2010, 0, 9, 0, 1];
        assert_eq!(proc.process_yieldable(0, &commands, &ctx, false), None);
        // Same with a payload of 64 bits, and reductions that add to either.
        let add = 6 | (5 << 27);
        for (payload_high, operation) in [(3, 1 | (1 << 24)), (1, add | (1 << 24)), (1, add)] {
            let commands = [
                inc_method(0, 0x5C / 4, 5),
                0x2010,
                0,
                9,
                payload_high,
                operation,
            ];
            assert_eq!(proc.process_yieldable(0, &commands, &ctx, false), None);
        }
        // There is nothing to reduce where nothing is mapped.
        let commands = [inc_method(0, 0x5C / 4, 5), 0x100_0000, 0, 9, 0, add];
        assert_eq!(proc.process_yieldable(0, &commands, &ctx, false), None);
        assert_eq!(
            *ctx.semaphore_releases.lock(),
            [
                (0x2000, Some(7)),
                (0x2000, Some(14)),
                (0x2010, Some(9)),
                (0x2010, Some((3 << 32) | 9)),
                (0x2010, Some((4 << 32) | 0x12)),
                (0x2010, Some(27)),
                (0x100_0000, None),
            ]
        );
        assert!(ctx.semaphore_acquires.lock().is_empty());
        assert_eq!(ctx.cpu_sync_count.load(Ordering::SeqCst), 0);
    }

    /// Channels that count up a semaphore, rather than releasing it with a value, are who
    /// an acquire of it waits for all the same.
    #[test]
    fn acquiring_reduced_semaphores_preserves_guest_write_journal() {
        use crate::engine::guest_write_journal::GuestWriteJournal;
        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::memory::BufferCache;
        use crate::memory::buffer::tests_support::make_test_deps;
        use ryujinx_common::configuration::DirtyHacks;

        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();
        let (renderer, phys, buffer_ctx) = make_test_deps(0x1000);
        let cache = BufferCache::new(renderer, phys, buffer_ctx);
        let context = GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        );
        let journal = GuestWriteJournal::default();
        let searched = journal.prepare_bda_sync(&context, &cache);

        let add = 5 << 27;
        let is_64bit = 1 << 24;
        for value in 1..4 {
            // Release by adding 1, and acquire that.
            let commands = [
                inc_method(0, 0x10 / 4, 4),
                0,
                0x2000,
                1,
                16 | add,
                inc_method(0, 0x18 / 4, 2),
                value,
                1,
                // Ampere, with 32 and 64 bits.
                inc_method(0, 0x5C / 4, 5),
                0x2010,
                0,
                1,
                0,
                6 | add,
                inc_method(0, 0x64 / 4, 3),
                value,
                0,
                0,
                inc_method(0, 0x5C / 4, 5),
                0x2020,
                0,
                1,
                1,
                6 | add | is_64bit,
                inc_method(0, 0x64 / 4, 3),
                value,
                value,
                is_64bit,
            ];
            assert_eq!(proc.process_yieldable(0, &commands, &ctx, false), None);
            for (gpu_va, payload) in std::mem::take(&mut *ctx.semaphore_releases.lock()) {
                let payload = payload.expect("read back");
                journal.record_semaphore_release(&ctx.mm, gpu_va, 16, payload);
            }
            let acquires = std::mem::take(&mut *ctx.semaphore_acquires.lock());
            assert_eq!(acquires.len(), 3);
            for (gpu_va, payload) in acquires {
                assert_eq!(payload, value as u32);
                journal.note_semaphore_acquire(&ctx.mm, gpu_va, payload);
                journal.advance_sequence(&context);
                assert_eq!(
                    journal.prepare_bda_sync(&context, &cache),
                    searched,
                    "{gpu_va:#x}"
                );
            }
        }
        assert_eq!(ctx.cpu_sync_count.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn syncpoint_wait_resumes_after_timeout() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();
        let commands = syncpoint_wait_commands();
        assert_eq!(proc.process_yieldable(0, &commands, &ctx, false), Some(2));

        let wait = proc.syncpoint_wait.as_mut().unwrap();
        wait.since = Instant::now()
            .checked_sub(SYNCPOINT_WAIT_TIMEOUT)
            .expect("host uptime exceeds the timeout");
        assert!(!proc.is_waiting_on_syncpoint(&ctx.sync));
        assert_eq!(proc.process_yieldable(0, &commands[2..], &ctx, false), None);
        assert!(proc.syncpoint_wait.is_none());
        assert_eq!(ctx.engine_writes.lock().len(), 1);
    }

    #[test]
    fn empty_command_buffer_flushes_ubo() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();
        proc.process(0, &[], &ctx);
        assert_eq!(ctx.flush_ubo_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn inc_method_dispatches_to_subchannel() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // IncMethod: subchannel=0, method=0x100, count=2, followed by 2 data words
        let commands = vec![
            inc_method(0, 0x100, 2),
            0xAABB, // data for method 0x100
            0xCCDD, // data for method 0x101
        ];

        proc.process(0, &commands, &ctx);

        let writes = ctx.engine_writes.lock();
        assert_eq!(writes.len(), 2);
        assert_eq!(
            writes[0],
            EngineWrite {
                subchannel: 0,
                byte_offset: 0x100 * 4,
                argument: 0xAABB
            }
        );
        assert_eq!(
            writes[1],
            EngineWrite {
                subchannel: 0,
                byte_offset: 0x101 * 4,
                argument: 0xCCDD
            }
        );
    }

    #[test]
    fn non_inc_method_keeps_same_offset() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // NonIncMethod: subchannel=1, method=0x200, count=3
        let commands = vec![non_inc_method(1, 0x200, 3), 10, 20, 30];

        proc.process(0, &commands, &ctx);

        let writes = ctx.engine_writes.lock();
        assert_eq!(writes.len(), 3);
        // All writes go to the same offset
        for (i, w) in writes.iter().enumerate() {
            assert_eq!(w.subchannel, 1);
            assert_eq!(w.byte_offset, 0x200 * 4);
            assert_eq!(w.argument, (i as i32 + 1) * 10);
        }
    }

    #[test]
    fn one_inc_increments_once_then_stays() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // OneInc: subchannel=0, method=0x300, count=3
        let commands = vec![one_inc_method(0, 0x300, 3), 1, 2, 3];

        proc.process(0, &commands, &ctx);

        let writes = ctx.engine_writes.lock();
        assert_eq!(writes.len(), 3);
        // First: 0x300, second: 0x301, third: 0x301 (non-incrementing)
        assert_eq!(writes[0].byte_offset, 0x300 * 4);
        assert_eq!(writes[1].byte_offset, 0x301 * 4);
        assert_eq!(writes[2].byte_offset, 0x301 * 4);
    }

    #[test]
    fn immd_data_method_dispatches_inline() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // ImmdDataMethod: subchannel=2, method=0x80, immd=42
        let commands = vec![immd_data_method(2, 0x80, 42)];

        proc.process(0, &commands, &ctx);

        let writes = ctx.engine_writes.lock();
        assert_eq!(writes.len(), 1);
        assert_eq!(
            writes[0],
            EngineWrite {
                subchannel: 2,
                byte_offset: 0x80 * 4,
                argument: 42
            }
        );
    }

    #[test]
    fn fifo_class_register_write() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // IncMethod to offset 0x44 (< 0x60, FIFO class), count=1
        let commands = vec![inc_method(0, 0x44, 1), 0x1234];

        proc.process(0, &commands, &ctx);

        // Should be written to FIFO class, not engine
        let writes = ctx.engine_writes.lock();
        assert_eq!(writes.len(), 0);

        // Read back from FIFO class state
        let val = proc.fifo_class().read(0x44 * 4);
        assert_eq!(val, 0x1234);
    }

    #[test]
    fn fast_i2m_buffer_update() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // NonIncMethod: subchannel=0, method=LoadInlineData (0x6D), count=4
        let commands = vec![
            non_inc_method(0, LOAD_INLINE_DATA_METHOD_OFFSET, 4),
            100,
            200,
            300,
            400,
        ];

        proc.process(0, &commands, &ctx);

        // Should go through fast I2M path, not individual writes
        let writes = ctx.engine_writes.lock();
        assert_eq!(writes.len(), 0);

        let loads = ctx.inline_loads.lock();
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].subchannel, 0);
        assert_eq!(loads[0].data, vec![100, 200, 300, 400]);
    }

    #[test]
    fn fast_i2m_subchannel_2() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // NonIncMethod: subchannel=2, method=LoadInlineData, count=2
        let commands = vec![non_inc_method(2, LOAD_INLINE_DATA_METHOD_OFFSET, 2), 55, 66];

        proc.process(0, &commands, &ctx);

        let loads = ctx.inline_loads.lock();
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].subchannel, 2);
        assert_eq!(loads[0].data, vec![55, 66]);
    }

    #[test]
    fn no_fast_i2m_for_subchannel_3() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // NonIncMethod: subchannel=3, method=LoadInlineData, count=1
        // Subchannel 3 is NOT eligible for fast I2M path
        let commands = vec![non_inc_method(3, LOAD_INLINE_DATA_METHOD_OFFSET, 1), 77];

        proc.process(0, &commands, &ctx);

        // Should go through normal write path
        let loads = ctx.inline_loads.lock();
        assert_eq!(loads.len(), 0);

        let writes = ctx.engine_writes.lock();
        assert_eq!(writes.len(), 1);
    }

    #[test]
    fn fast_uniform_buffer_update() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // NonIncMethod: subchannel doesn't matter for UBO, method=0x8E4, count=3
        let commands = vec![
            non_inc_method(0, UNIFORM_BUFFER_UPDATE_DATA_METHOD_OFFSET, 3),
            0xA,
            0xB,
            0xC,
        ];

        proc.process(0, &commands, &ctx);

        let updates = ctx.ubo_updates.lock();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0], vec![0xA, 0xB, 0xC]);

        // Should NOT go through normal write path
        let writes = ctx.engine_writes.lock();
        assert_eq!(writes.len(), 0);
    }

    #[test]
    fn fast_uniform_buffer_update_inc_method() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // IncMethod across 0x8E4..0x8E8 (all within 0x8E4..0x8F4 alias window)
        let commands = vec![
            inc_method(0, UNIFORM_BUFFER_UPDATE_DATA_METHOD_OFFSET, 4),
            0x11,
            0x22,
            0x33,
            0x44,
        ];

        proc.process(0, &commands, &ctx);

        let updates = ctx.ubo_updates.lock();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0], vec![0x11, 0x22, 0x33, 0x44]);

        let writes = ctx.engine_writes.lock();
        assert_eq!(writes.len(), 0);
    }

    #[test]
    fn multiple_commands_in_sequence() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        let commands = vec![
            // First: IncMethod sub=0, method=0x100, count=1
            inc_method(0, 0x100, 1),
            42,
            // Second: ImmdDataMethod sub=1, method=0x200, immd=99
            immd_data_method(1, 0x200, 99),
        ];

        proc.process(0, &commands, &ctx);

        let writes = ctx.engine_writes.lock();
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[0].subchannel, 0);
        assert_eq!(writes[0].byte_offset, 0x100 * 4);
        assert_eq!(writes[0].argument, 42);
        assert_eq!(writes[1].subchannel, 1);
        assert_eq!(writes[1].byte_offset, 0x200 * 4);
        assert_eq!(writes[1].argument, 99);
    }

    #[test]
    fn wait_for_idle_triggers_barrier() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // Write to FIFO WaitForIdle register: offset 0x44 = wait_for_idle/4
        // WaitForIdle byte offset is 0x110, so method offset = 0x110/4 = 0x44
        let commands = vec![
            inc_method(0, 0x110 / 4, 1),
            0, // argument
        ];

        proc.process(0, &commands, &ctx);

        assert!(ctx.deferred_draws_count.load(Ordering::SeqCst) >= 1);
        assert!(ctx.barrier_count.load(Ordering::SeqCst) >= 1);
    }

    #[test]
    fn syncpoint_increment_creates_a_syncpoint_sync() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();
        // SyncpointB: increment syncpoint 5
        let commands = [inc_method(0, 0x74 / 4, 1), 5 << 8 | 1];
        proc.process(0, &commands, &ctx);

        assert_eq!(ctx.sync.get_syncpoint_value(5), 1);
        // Whether it is strict as well depends on state shared with other tests.
        let flags = ctx.host_sync_flags.lock();
        assert_eq!(flags.len(), 1);
        assert!(flags[0].contains(HostSyncFlags::SYNCPOINT));
    }

    #[test]
    fn set_reference_triggers_cmd_barrier() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // SetReference byte offset = 0x50, method offset = 0x50/4 = 0x14
        let commands = vec![inc_method(0, 0x50 / 4, 1), 0];

        proc.process(0, &commands, &ctx);

        assert!(ctx.cmd_barrier_count.load(Ordering::SeqCst) >= 1);
        assert!(ctx.host_sync_count.load(Ordering::SeqCst) >= 1);
        assert_eq!(*ctx.host_sync_flags.lock(), [HostSyncFlags::STRICT]);
    }

    #[test]
    fn macro_execution_on_last_call() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // Macro at offset >= 0xE00. Macro index = (offset >> 1) & 0x7F.
        // offset = 0xE00 => macro_index = (0xE00 >> 1) & 0x7F = 0x700 & 0x7F = 0
        // Even offset => MmeStart, odd offset => MmePushArgument

        // ImmdDataMethod to offset 0xE00 (even = MmeStart), subchannel=0
        // This is isLastCall=true since ImmdData is always last.
        let commands = vec![immd_data_method(0, 0xE00, 123)];

        proc.process(0, &commands, &ctx);

        let macros = ctx.macro_calls.lock();
        assert_eq!(macros.len(), 1);
        assert_eq!(macros[0], (0, 0)); // subchannel=0, macro_index=0
    }

    #[test]
    fn macro_push_then_execute() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // IncMethod: subchannel=0, method=0xE00 (MmeStart macro 0), count=2
        // First word = argument for MmeStart (even offset 0xE00)
        // Second word = argument for MmePush (offset 0xE01, odd)
        let commands = vec![
            inc_method(0, 0xE00, 2),
            11, // MmeStart argument
            22, // MmePush argument (last call)
        ];

        proc.process(0, &commands, &ctx);

        let macros = ctx.macro_calls.lock();
        // Macro should be called on last word (0xE01)
        assert_eq!(macros.len(), 1);
    }

    /// Macro arguments are queued in order, whether the whole call is in one
    /// command buffer or split across several.
    #[test]
    fn macro_arguments_are_queued_in_order_across_buffer_splits() {
        // OneInc: `MmeStart` argument, then four `MmePushArgument` words.
        let words = [one_inc_method(0, 0xE04, 5), 10, 11, 12, 13, 14];
        for split in 1..=words.len() {
            let mut proc = GPFifoProcessor::new();
            let ctx = MockContext::new();
            // Load a macro whose hash matches no HLE entry into slot 2.
            proc.process(0, &[inc_method(0, 0x120 / 4 - 1, 2), 2, 0], &ctx);

            proc.process(0x1000, &words[..split], &ctx);
            assert_eq!(
                ctx.macro_calls.lock().len(),
                usize::from(split == words.len()),
                "the macro only runs once its last argument arrived (split={split})",
            );
            proc.process(0x1000 + split as u64 * 4, &words[split..], &ctx);

            assert_eq!(*ctx.macro_calls.lock(), vec![(0, 2)], "split={split}");
            let queued: Vec<(u64, i32)> = proc
                .fifo_class_mut()
                .take_macro_arguments(2)
                .iter()
                .map(|w| (w.gpu_va, w.word))
                .collect();
            assert_eq!(
                queued,
                vec![(0x1008, 11), (0x100c, 12), (0x1010, 13), (0x1014, 14)],
                "split={split}",
            );
        }
    }

    #[test]
    fn shadow_ram_control_forwarded() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // SetMmeShadowRamControl byte offset = 0x124, method = 0x124/4 = 0x49
        let commands = vec![
            inc_method(0, 0x124 / 4, 1),
            2, // shadow ram control value
        ];

        proc.process(0, &commands, &ctx);

        assert_eq!(ctx.shadow_ram_control.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn process_flushes_ubo_at_end() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        let commands = vec![inc_method(0, 0x100, 1), 42];

        proc.process(0, &commands, &ctx);

        assert_eq!(ctx.flush_ubo_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn create_pending_syncs_after_wait_for_idle() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // WaitForIdle sets pending
        let commands = vec![inc_method(0, 0x110 / 4, 1), 0];
        proc.process(0, &commands, &ctx);

        assert!(proc.fifo_class().is_sync_pending());

        // Clear pending
        proc.create_pending_syncs(&ctx);
        assert!(!proc.fifo_class().is_sync_pending());
    }

    #[test]
    fn macros_only_take_back_flush_skips_of_their_own_channel() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();
        let call = [immd_data_method(0, 0xE00, 0)];

        ctx.flush_skips.store(7, Ordering::SeqCst);
        proc.process(0, &call, &ctx);
        assert_eq!(ctx.flush_skips.load(Ordering::SeqCst), 7);

        proc.set_flush_skips(2, &ctx);
        assert_eq!(ctx.flush_skips.load(Ordering::SeqCst), 2);
        proc.process(0, &call, &ctx);
        assert_eq!(ctx.flush_skips.load(Ordering::SeqCst), 0);
        assert!(!proc.flush_skips_active);
        assert_eq!(ctx.macro_calls.lock().len(), 2);
    }

    #[test]
    fn ampere_report_semaphore_burst_batches_0x56_to_0x5a_and_caps_at_0x5b() {
        /// Context that records batch and slice-macro calls explicitly.
        struct BatchSpy {
            inner: MockContext,
            batches: Mutex<Vec<(i32, bool, bool, Vec<i32>)>>,
            slice_macros: Mutex<Vec<(i32, usize, u64, Vec<i32>)>>,
        }
        impl ProcessorContext for BatchSpy {
            fn memory_manager(&self) -> &MemoryManager {
                self.inner.memory_manager()
            }
            fn get_timestamp(&self) -> u64 {
                0
            }
            fn capabilities(&self) -> &Capabilities {
                self.inner.capabilities()
            }
            fn enable_macro_hle(&self) -> bool {
                false
            }
            fn synchronization(&self) -> &SynchronizationManager {
                self.inner.synchronization()
            }
            fn create_host_sync_if_needed(&self, flags: HostSyncFlags) {
                self.inner.create_host_sync_if_needed(flags);
            }
            fn advance_sequence(&self) {
                self.inner.advance_sequence();
            }
            fn pipeline_barrier(&self) {
                self.inner.pipeline_barrier();
            }
            fn pipeline_command_buffer_barrier(&self) {
                self.inner.pipeline_command_buffer_barrier();
            }
            fn refresh_modified_textures(&self) {
                self.inner.refresh_modified_textures();
            }
            fn set_flush_skips(&self, count: i32) {
                self.inner.set_flush_skips(count);
            }
            fn write_subchannel(
                &self,
                subchannel: i32,
                byte_offset: i32,
                argument: i32,
                fifo_class: &mut GPFifoClass,
            ) {
                self.inner
                    .write_subchannel(subchannel, byte_offset, argument, fifo_class);
            }
            fn write_subchannel0_batch(
                &self,
                start_method: i32,
                non_incrementing: bool,
                increment_once: bool,
                data: &[i32],
                fifo_class: &mut GPFifoClass,
            ) {
                self.batches.lock().push((
                    start_method,
                    non_incrementing,
                    increment_once,
                    data.to_vec(),
                ));
                let mut method = start_method;
                let mut non_inc = non_incrementing;
                for &arg in data {
                    self.inner.write_subchannel(0, method * 4, arg, fifo_class);
                    if !non_inc {
                        method += 1;
                    }
                    if increment_once {
                        non_inc = true;
                    }
                }
            }
            fn load_inline_data(&self, subchannel: i32, data: &[i32]) {
                self.inner.load_inline_data(subchannel, data);
            }
            fn constant_buffer_update(&self, data: &[i32]) {
                self.inner.constant_buffer_update(data);
            }
            fn flush_ubo_dirty(&self) {
                self.inner.flush_ubo_dirty();
            }
            fn perform_deferred_draws(&self) {
                self.inner.perform_deferred_draws();
            }
            fn set_shadow_ram_control(&self, control: i32) {
                self.inner.set_shadow_ram_control(control);
            }
            fn force_all_dirty(&self) {
                self.inner.force_all_dirty();
            }
            fn execute_macro(
                &self,
                subchannel: i32,
                macro_index: usize,
                fifo_class: &mut GPFifoClass,
            ) {
                self.inner
                    .execute_macro(subchannel, macro_index, fifo_class);
            }
            fn execute_macro_slice(
                &self,
                subchannel: i32,
                macro_index: usize,
                rest_va: u64,
                rest_args: &[i32],
                fifo_class: &mut GPFifoClass,
            ) {
                self.slice_macros.lock().push((
                    subchannel,
                    macro_index,
                    rest_va,
                    rest_args.to_vec(),
                ));
                self.inner
                    .execute_macro(subchannel, macro_index, fifo_class);
            }
        }

        let mut proc = GPFifoProcessor::new();
        let spy = BatchSpy {
            inner: MockContext::new(),
            batches: Mutex::new(Vec::new()),
            slice_macros: Mutex::new(Vec::new()),
        };

        // 1) IncMethod(sub=0, 0x56, 5) batches all 5 Ampere report-semaphore words in 1 batch.
        let cmds_exact = [inc_method(0, 0x56, 5), 10, 20, 0x1000, 0, 1];
        proc.process_with(0x2000, &cmds_exact, &spy);
        assert_eq!(
            *spy.batches.lock(),
            vec![(0x56, false, false, vec![10, 20, 0x1000, 0, 1])]
        );

        // 2) IncMethod(sub=0, 0x56, 12) caps the first sub0 batch at 0x5a (5 words),
        //    routes 0x5b..=0x5f to the GPFIFO class (NOT sub0!), and batches
        //    0x60..=0x61 back on sub0!
        spy.batches.lock().clear();
        spy.inner.engine_writes.lock().clear();
        let cmds_overflow = [
            inc_method(0, 0x56, 12),
            1,
            2,
            3,
            4,
            5,
            0xB1,
            0xB2,
            0xB3,
            0xB4,
            0xB5,
            0xC0,
            0xC1,
        ];
        proc.process_with(0x3000, &cmds_overflow, &spy);
        assert_eq!(
            *spy.batches.lock(),
            vec![
                (0x56, false, false, vec![1, 2, 3, 4, 5]),
                (0x60, false, false, vec![0xC0, 0xC1]),
            ]
        );
        let offsets: Vec<i32> = spy
            .inner
            .engine_writes
            .lock()
            .iter()
            .map(|w| w.byte_offset)
            .collect();
        assert_eq!(
            offsets,
            vec![0x158, 0x15c, 0x160, 0x164, 0x168, 0x180, 0x184]
        );

        // 3) Complete-macro slice fast path covers Immd, OneInc, NonInc(1), Inc(1..=2)
        //    and does NOT hijack Inc(3) (which advances across macro slots).
        let macro_cmds = [
            immd_data_method(0, 0xE00, 11), // slot 0: Immd
            one_inc_method(0, 0xE02, 3),
            21,
            22,
            23, // slot 1: OneInc(3)
            non_inc_method(0, 0xE04, 1),
            31, // slot 2: NonInc(1)
            inc_method(0, 0xE06, 1),
            41, // slot 3: Inc(1)
            inc_method(0, 0xE08, 2),
            51,
            52, // slot 4: Inc(2)
            inc_method(0, 0xE0A, 3),
            61,
            62,
            63, // slots 5 & 6: Inc(3) -> slow path
        ];
        proc.process_with(0x4000, &macro_cmds, &spy);
        assert_eq!(
            *spy.slice_macros.lock(),
            vec![
                (0, 0, u64::MAX, vec![]),
                (0, 1, 0x4000 + 12, vec![22, 23]),
                (0, 2, u64::MAX, vec![]),
                (0, 3, 0x4000 + 36, vec![]),
                (0, 4, 0x4000 + 44, vec![52]),
            ]
        );
        assert_eq!(
            *spy.inner.macro_calls.lock(),
            vec![(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 6)]
        );
    }

    #[test]
    fn non_sub0_engine_packets_batch_and_match_word_by_word_writes() {
        struct NonSub0BatchSpy {
            inner: MockContext,
            batches: Mutex<Vec<(i32, i32, bool, bool, Vec<i32>)>>,
        }
        impl ProcessorContext for NonSub0BatchSpy {
            fn memory_manager(&self) -> &MemoryManager {
                self.inner.memory_manager()
            }
            fn get_timestamp(&self) -> u64 {
                self.inner.get_timestamp()
            }
            fn capabilities(&self) -> &Capabilities {
                self.inner.capabilities()
            }
            fn enable_macro_hle(&self) -> bool {
                self.inner.enable_macro_hle()
            }
            fn synchronization(&self) -> &SynchronizationManager {
                self.inner.synchronization()
            }
            fn create_host_sync_if_needed(&self, flags: HostSyncFlags) {
                self.inner.create_host_sync_if_needed(flags);
            }
            fn advance_sequence(&self) {
                self.inner.advance_sequence();
            }
            fn pipeline_barrier(&self) {
                self.inner.pipeline_barrier();
            }
            fn pipeline_command_buffer_barrier(&self) {
                self.inner.pipeline_command_buffer_barrier();
            }
            fn refresh_modified_textures(&self) {
                self.inner.refresh_modified_textures();
            }
            fn set_flush_skips(&self, count: i32) {
                self.inner.set_flush_skips(count);
            }
            fn write_subchannel(
                &self,
                subchannel: i32,
                byte_offset: i32,
                argument: i32,
                fifo_class: &mut GPFifoClass,
            ) {
                self.inner
                    .write_subchannel(subchannel, byte_offset, argument, fifo_class);
            }
            fn write_subchannel_batch(
                &self,
                subchannel: i32,
                start_method: i32,
                non_incrementing: bool,
                increment_once: bool,
                data: &[i32],
                fifo_class: &mut GPFifoClass,
            ) {
                self.batches.lock().push((
                    subchannel,
                    start_method,
                    non_incrementing,
                    increment_once,
                    data.to_vec(),
                ));
                let mut method = start_method;
                let mut non_inc = non_incrementing;
                for &arg in data {
                    self.inner
                        .write_subchannel(subchannel, method * 4, arg, fifo_class);
                    if !non_inc {
                        method += 1;
                    }
                    if increment_once {
                        non_inc = true;
                    }
                }
            }
            fn load_inline_data(&self, subchannel: i32, data: &[i32]) {
                self.inner.load_inline_data(subchannel, data);
            }
            fn constant_buffer_update(&self, data: &[i32]) {
                self.inner.constant_buffer_update(data);
            }
            fn flush_ubo_dirty(&self) {
                self.inner.flush_ubo_dirty();
            }
            fn perform_deferred_draws(&self) {
                self.inner.perform_deferred_draws();
            }
            fn set_shadow_ram_control(&self, control: i32) {
                self.inner.set_shadow_ram_control(control);
            }
            fn force_all_dirty(&self) {
                self.inner.force_all_dirty();
            }
            fn execute_macro(
                &self,
                subchannel: i32,
                macro_index: usize,
                fifo_class: &mut GPFifoClass,
            ) {
                self.inner
                    .execute_macro(subchannel, macro_index, fifo_class);
            }
        }

        // Mix incrementing (subch 1 compute inline QMD + subch 4 DMA),
        // non-incrementing (subch 3 2D), and increment-once (subch 1).
        let cmds = [
            inc_method(1, 0xC8, 3),
            10,
            20,
            30,
            non_inc_method(3, 0x80, 2),
            40,
            50,
            one_inc_method(4, 0x100, 3),
            60,
            70,
            80,
        ];

        let mut proc_batched = GPFifoProcessor::new();
        let spy = NonSub0BatchSpy {
            inner: MockContext::new(),
            batches: Mutex::new(Vec::new()),
        };
        proc_batched.process_with(0x1000, &cmds, &spy);

        // Reference: default `ProcessorContext::write_subchannel_batch` falls
        // back to word-by-word `write_subchannel`.
        let mut proc_ref = GPFifoProcessor::new();
        let ref_ctx = MockContext::new();
        proc_ref.process_with(0x1000, &cmds, &ref_ctx);

        assert_eq!(
            *spy.batches.lock(),
            vec![
                (1, 0xC8, false, false, vec![10, 20, 30]),
                (3, 0x80, true, false, vec![40, 50]),
                (4, 0x100, false, true, vec![60, 70, 80]),
            ]
        );
        let spy_writes: Vec<(i32, i32, i32)> = spy
            .inner
            .engine_writes
            .lock()
            .iter()
            .map(|w| (w.subchannel, w.byte_offset, w.argument))
            .collect();
        let ref_writes: Vec<(i32, i32, i32)> = ref_ctx
            .engine_writes
            .lock()
            .iter()
            .map(|w| (w.subchannel, w.byte_offset, w.argument))
            .collect();
        assert_eq!(spy_writes, ref_writes);
        assert_eq!(
            spy_writes,
            vec![
                (1, 0x320, 10),
                (1, 0x324, 20),
                (1, 0x328, 30),
                (3, 0x200, 40),
                (3, 0x200, 50),
                (4, 0x400, 60),
                (4, 0x404, 70),
                (4, 0x404, 80),
            ]
        );
    }
}
