// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! High-level emulation (HLE) of well-known NVN MME macros.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.MME.MacroHLE`.
//!
//! When a guest macro matches a known hash in `macro_hle_table`,
//! executing its HLE implementation directly avoids interpreting the macro
//! word-by-word and unlocks GPU-driven indirect draw paths (`DrawElementsIndirect`,
//! `MultiDrawElementsIndirectCount`).

use std::collections::VecDeque;

use ryujinx_graphics_gal::{PrimitiveTopology, Renderer};
use ryujinx_memory::range::MultiRange;

use super::{FifoWord, MacroHleFunctionName, Mme2SharedState};
use crate::engine::SetMmeShadowRamControlMode;
use crate::engine::threed::IndirectDrawType;
use crate::engine::threed::ThreeDClass;
use crate::engine::threed::state_updater::StateUpdaterDeps;
use crate::engine::threed::threed_class::{PacketDeps, PacketFastDeps};
use crate::memory::{BufferStage, PTE_UNMAPPED};

/// Zero-overhead `RYUJINX_DIAG_STATS=1` breakdown of synchronous `flush_range` /
/// tracked-pushbuffer readback callers so every remaining `get_buf_data` or
/// tracked pushbuffer stall can be attributed to its exact callsite.
pub(crate) mod flush_range_diag {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Callsite identifier for [`record`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(usize)]
    pub enum Site {
        /// `draw_elements_indirect_args` CPU readback fallback.
        IndElem = 0,
        /// `draw_arrays_indirect_args` CPU readback fallback.
        IndArr = 1,
        /// `ampere_draw_mesh_tasks_indirect_args` CPU readback fallback.
        IndMesh = 2,
        /// `ampere_multi_draw_mesh_tasks_indirect_count_args` CPU readback fallback.
        MultiMesh = 3,
        /// `multi_draw_indirect_count_args` non-zero `start_draw` count read.
        MultiDraw = 4,
        /// `DrawManager` `IND-MESH` count-buffer `flush_range` fallback.
        DmMeshCnt = 5,
        /// `DrawManager` `IND-MESH` indirect-buffer `flush_range` fallback.
        DmMeshInd = 6,
        /// `sync_mme_dma_read` SSBO `flush_modified_range`.
        MmeDmaMod = 7,
        /// `sync_mme_dma_read` BDA `buf.flush`.
        MmeDmaBda = 8,
        /// `BatchEntryFeed::finish_and_next` tracked lazy pushbuffer read.
        PbTracked = 9,
    }

    const SITE_COUNT: usize = 10;
    const SITE_NAMES: [&str; SITE_COUNT] = [
        "ind_elem",
        "ind_arr",
        "ind_mesh",
        "multi_mesh",
        "multi_draw",
        "dm_mesh_cnt",
        "dm_mesh_ind",
        "mme_dma_mod",
        "mme_dma_bda",
        "pb_tracked",
    ];

    static COUNTS: [AtomicU64; SITE_COUNT] = [const { AtomicU64::new(0) }; SITE_COUNT];
    static NS: [AtomicU64; SITE_COUNT] = [const { AtomicU64::new(0) }; SITE_COUNT];

    /// Returns `true` when `RYUJINX_DIAG_STATS` is enabled.
    #[inline]
    pub fn enabled() -> bool {
        crate::engine::gpfifo::gpfifo_processor::sub0_diag::enabled()
    }

    /// Records one synchronous readback / flush call at `site`.
    #[inline]
    pub fn record(site: Site, elapsed_ns: u64) {
        let idx = site as usize;
        COUNTS[idx].fetch_add(1, Ordering::Relaxed);
        NS[idx].fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    /// Emits `[diag-flush-range]` when `RYUJINX_DIAG_STATS=1` and any site fired.
    #[allow(clippy::cast_precision_loss)]
    pub fn dump() {
        if !enabled() {
            return;
        }
        let mut parts = Vec::new();
        for (i, name) in SITE_NAMES.iter().enumerate() {
            let c = COUNTS[i].load(Ordering::Relaxed);
            if c > 0 {
                let ms = NS[i].load(Ordering::Relaxed) as f64 / 1e6;
                parts.push(format!("{name}={c}({ms:.1}ms)"));
            }
        }
        if !parts.is_empty() {
            eprintln!("[diag-flush-range] {}", parts.join(" "));
        }
    }
}

/// Zero-copy view of trailing macro parameters (either a direct slice into a
/// pushbuffer command buffer or a mutable fallback `VecDeque<FifoWord>`).
pub enum MacroArgs<'a> {
    /// Contiguous pushbuffer slice starting at `base_va` (zero `FifoWord`
    /// materialization or `VecDeque` traffic).
    Slice {
        /// Remaining argument words.
        words: &'a [i32],
        /// GPU virtual address of `words[0]`.
        base_va: u64,
        /// Next unread index into `words`.
        pos: usize,
    },
    /// Fallback FIFO for multi-packet or split command-buffer macro calls.
    Fifo(&'a mut VecDeque<FifoWord>),
}

impl<'a> MacroArgs<'a> {
    /// Wraps a contiguous pushbuffer slice starting at `base_va`.
    #[inline]
    #[must_use]
    pub const fn from_slice(words: &'a [i32], base_va: u64) -> Self {
        Self::Slice {
            words,
            base_va,
            pos: 0,
        }
    }

    /// Wraps a mutable `VecDeque<FifoWord>`.
    #[inline]
    #[must_use]
    pub fn from_fifo(fifo: &'a mut VecDeque<FifoWord>) -> Self {
        Self::Fifo(fifo)
    }

    /// Returns how many argument words remain.
    #[inline]
    #[must_use]
    pub fn remaining(&self) -> usize {
        match self {
            Self::Slice { words, pos, .. } => words.len().saturating_sub(*pos),
            Self::Fifo(fifo) => fifo.len(),
        }
    }

    /// Peeks the next argument word without consuming it.
    #[inline]
    #[must_use]
    pub fn peek_word(&self) -> Option<i32> {
        self.peek_word_at(0)
    }

    /// Peeks the argument word `offset` positions ahead without consuming it.
    #[inline]
    #[must_use]
    pub fn peek_word_at(&self, offset: usize) -> Option<i32> {
        match self {
            Self::Slice { words, pos, .. } => words.get(pos.saturating_add(offset)).copied(),
            Self::Fifo(fifo) => fifo.get(offset).map(|fw| fw.word),
        }
    }

    /// Pops the next argument word, warning and returning `0` if none remain.
    #[inline]
    pub fn next_word(&mut self) -> i32 {
        match self {
            Self::Slice { words, pos, .. } => {
                if let Some(&w) = words.get(*pos) {
                    *pos += 1;
                    w
                } else {
                    warn_missing_macro_arg();
                    0
                }
            }
            Self::Fifo(fifo) => fetch_param(fifo).word,
        }
    }

    /// Pops the next argument word along with its GPU virtual address.
    #[inline]
    pub fn next_fifo_word(&mut self) -> FifoWord {
        match self {
            Self::Slice {
                words,
                base_va,
                pos,
            } => {
                if let Some(&w) = words.get(*pos) {
                    let va = base_va.wrapping_add((*pos as u64) * 4);
                    *pos += 1;
                    FifoWord::new(va, w)
                } else {
                    warn_missing_macro_arg();
                    FifoWord::new(0, 0)
                }
            }
            Self::Fifo(fifo) => fetch_param(fifo),
        }
    }

    /// Pops the next argument if one exists (without warning on exhaustion).
    #[inline]
    pub fn pop_fifo_word(&mut self) -> Option<FifoWord> {
        match self {
            Self::Slice {
                words,
                base_va,
                pos,
            } => {
                let &w = words.get(*pos)?;
                let va = base_va.wrapping_add((*pos as u64) * 4);
                *pos += 1;
                Some(FifoWord::new(va, w))
            }
            Self::Fifo(fifo) => fifo.pop_front(),
        }
    }

    /// Extracts `N` consecutive words directly from a `Slice` variant,
    /// returning `(first_word_gpu_va, words)` without per-word `FifoWord`
    /// construction. Returns `None` for `Fifo` or if fewer than `N` words
    /// remain (leaving `self` untouched).
    #[inline]
    fn take_contiguous_slice<const N: usize>(&mut self) -> Option<(u64, [i32; N])> {
        if let Self::Slice {
            words,
            base_va,
            pos,
        } = self
        {
            let end = pos.checked_add(N)?;
            let slice = words.get(*pos..end)?;
            let va = base_va.wrapping_add((*pos as u64) * 4);
            *pos = end;
            let mut out = [0i32; N];
            out.copy_from_slice(slice);
            Some((va, out))
        } else {
            None
        }
    }

    /// Pops two consecutive argument words, taking the contiguous slice fast
    /// path when backed by [`Self::Slice`].
    #[inline]
    fn next_words_2(&mut self) -> [i32; 2] {
        if let Some((_, words)) = self.take_contiguous_slice::<2>() {
            words
        } else {
            [self.next_word(), self.next_word()]
        }
    }

    /// Pops three consecutive argument words, taking the contiguous slice fast
    /// path when backed by [`Self::Slice`].
    #[inline]
    fn next_words_3(&mut self) -> [i32; 3] {
        if let Some((_, words)) = self.take_contiguous_slice::<3>() {
            words
        } else {
            [self.next_word(), self.next_word(), self.next_word()]
        }
    }

    /// Skips up to `count` remaining arguments.
    #[inline]
    pub fn skip(&mut self, count: usize) {
        match self {
            Self::Slice { words, pos, .. } => {
                *pos = (*pos).saturating_add(count).min(words.len());
            }
            Self::Fifo(fifo) => {
                let n = count.min(fifo.len());
                fifo.drain(..n);
            }
        }
    }

    /// Discards any remaining arguments.
    #[inline]
    pub fn clear(&mut self) {
        match self {
            Self::Slice { words, pos, .. } => *pos = words.len(),
            Self::Fifo(fifo) => fifo.clear(),
        }
    }
}

#[cold]
#[inline(never)]
fn warn_missing_macro_arg() {
    tracing::warn!(target: "gpu", "Macro attempted to fetch an inexistent argument.");
}

/// Sink abstraction allowing Ampere HLE core helpers to target either a live
/// [`ThreeDClass`] or a test recorder without duplicate closure borrows.
pub(super) trait AmpereHleSink {
    fn set_ub(&mut self, size: i32, addr_high: u32, addr_low: u32);
    fn write_reg(&mut self, offset: i32, value: i32);
}

const COLOR_LAYER_COUNT_OFFSET: i32 = 0x818;
const COLOR_STRUCT_SIZE: i32 = 0x40;
const ZETA_LAYER_COUNT_OFFSET: i32 = 0x1230;
const UNIFORM_BUFFER_BIND_VERTEX_OFFSET: i32 = 0x2410;
const FIRST_VERTEX_OFFSET: i32 = 0x1434;
const RENDER_ENABLE_ADDRESS_HIGH_OFFSET: i32 = 0x1550;
const RENDER_ENABLE_ADDRESS_LOW_OFFSET: i32 = 0x1554;
const RENDER_ENABLE_CONDITION_OFFSET: i32 = 0x1558;

const INDIRECT_INDEXED_DATA_ENTRY_SIZE: u64 = 0x14;
/// Size of a non-indexed indirect draw entry.
const INDIRECT_DATA_ENTRY_SIZE: u64 = 0x10;
/// Size of an indirect mesh draw entry: the task count, and the first task.
const INDIRECT_MESH_DATA_ENTRY_SIZE: u64 = 0x8;
/// Size of the pages that GPU virtual addresses are translated by.
const PAGE_SIZE: u64 = 0x1000;

const LOGIC_OP_OFFSET: i32 = 0x19C4;
const SHADER_ID_SCRATCH_OFFSET: i32 = 0x3470;
const SHADER_ADDRESS_SCRATCH_OFFSET: i32 = 0x3488;
const UPDATE_CONSTANT_BUFFER_ADDRESSES_BASE: i32 = 0x34A8;
const UPDATE_CONSTANT_BUFFER_SIZES_BASE: i32 = 0x34BC;
const UPDATE_CONSTANT_BUFFER_ADDRESS_CBU: i32 = 0x3460;

/// Executes pure-DRAM Ampere `MMEv2` HLE macros (and DRAM-only early exits
/// of `AmpereBindShaderProgram` / `AmpereBindUniformBuffer`) that do not touch
/// 3D or Compute engine registers.
///
/// Returns `true` if `function_name` was completely handled without needing any
/// engine lock. When returning `false`, `args` is left untouched.
#[inline]
pub fn try_execute_dram_only_args(
    function_name: MacroHleFunctionName,
    arg0: i32,
    args: &mut MacroArgs<'_>,
    shared: &mut Mme2SharedState,
) -> bool {
    match function_name {
        MacroHleFunctionName::NoOp => true,
        MacroHleFunctionName::AmpereWriteDram1 => {
            let val = args.next_word() as u32;
            shared.dram_write(arg0 as u32, val);
            true
        }
        MacroHleFunctionName::AmpereWriteDram2 => {
            let base = arg0 as u32;
            let v0 = args.next_word() as u32;
            let v1 = args.next_word() as u32;
            shared.dram_write(base, v0);
            shared.dram_write(base.wrapping_add(1), v1);
            true
        }
        MacroHleFunctionName::AmpereWriteDramBulk => {
            let header = arg0 as u32;
            let mut addr = header & 0xFFFF;
            let count = (header >> 16) & 0xFFFF;
            for _ in 0..count {
                let val = args.next_word() as u32;
                shared.dram_write(addr, val);
                addr = addr.wrapping_add(1);
            }
            true
        }
        MacroHleFunctionName::AmpereBindShaderProgram => {
            let r0_arg = arg0 as u32;
            let r2_base = r0_arg.wrapping_mul(4);
            let r5_slot = r2_base.wrapping_add(0x500);
            let cached_id = shared.dram_read(r5_slot);
            if let Some(peeked) = args.peek_word() {
                if peeked as u32 == cached_id {
                    let _ = args.next_word();
                    return true;
                }
            }
            let enable_mask = shared.dram_read(0x52c);
            let stage_bit = 1_u32 << (r0_arg & 31);
            if (enable_mask & stage_bit) == 0 {
                let r8_id = args.next_word() as u32;
                if r8_id == cached_id {
                    return true;
                }
                let r7_prog = args.next_word() as u32;
                let r6_cb = args.next_word() as u32;
                let r5_meta = args.next_word() as u32;
                shared.dram_write(r5_slot, r8_id);
                shared.dram_write(r2_base.wrapping_add(0x501), r7_prog);
                shared.dram_write(r2_base.wrapping_add(0x502), r6_cb);
                shared.dram_write(r2_base.wrapping_add(0x503), r5_meta);
                return true;
            }
            false
        }
        MacroHleFunctionName::AmpereBindUniformBuffer => {
            let r5 = arg0 as u32;
            if (r5 as i32) >= 8 {
                let mapped = shared.dram_read(0x520_u32.wrapping_add(r5));
                if (mapped as i32) >= 0xF {
                    let r4 = args.next_word() as u32;
                    let r3 = args.next_word() as u32;
                    let r2 = args.next_word() as u32;
                    let r1 = 0x480_u32 | ((r5 & 3) << 5) | ((r4 & 0xF) << 1);
                    shared.dram_write(r1, r3);
                    shared.dram_write(r1.wrapping_add(1), r2);
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// Executes pure-DRAM Ampere `MMEv2` HLE macros that do not touch 3D or
/// Compute engine registers (shared across subchannels 0 and 1).
///
/// Returns `true` if `function_name` was handled here.
#[inline]
pub fn try_execute_dram_only(
    function_name: MacroHleFunctionName,
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
) -> bool {
    let mut args = MacroArgs::from_fifo(fifo);
    try_execute_dram_only_args(function_name, arg0, &mut args, shared)
}

/// Executes subchannel-0 HLE macros that only touch [`ThreeDClass`] (and
/// `Mme2SharedState`), avoiding locking `BufferManager`, `TextureManager`, or
/// shared caches (`BufferCache`/`TextureCache`/`ShaderCache`/`SupportBufferUpdater`).
///
/// Returns `true` if `function_name` was handled here. When returning `false`,
/// `args` is left untouched.
pub fn try_execute_threed_only_args<R: Renderer + 'static>(
    function_name: MacroHleFunctionName,
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    shared: &mut Mme2SharedState,
) -> bool
where
    R::Program: 'static,
{
    match function_name {
        MacroHleFunctionName::AmpereUpdateUniformBufferState => {
            ampere_update_uniform_buffer_state(arg0, threed, shared);
            true
        }
        MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu => {
            ampere_update_uniform_buffer_state_cbu(arg0, threed, shared);
            true
        }
        MacroHleFunctionName::UpdateUniformBufferState => {
            update_uniform_buffer_state(arg0, threed);
            true
        }
        MacroHleFunctionName::UpdateUniformBufferStateCbu => {
            update_uniform_buffer_state_cbu(arg0, threed, 24320);
            true
        }
        MacroHleFunctionName::UpdateUniformBufferStateCbuV2 => {
            update_uniform_buffer_state_cbu(arg0, threed, 28672);
            true
        }
        MacroHleFunctionName::UpdateColorMasks => {
            update_color_masks_args(arg0, args, threed);
            true
        }
        MacroHleFunctionName::UpdateBlendState => {
            threed.write_plain_fast(LOGIC_OP_OFFSET, 0);
            let mut enables = [0u32; 8];
            for (i, slot) in enables.iter_mut().enumerate() {
                *slot = ((arg0 as u32) >> (i + 8)) & 1;
            }
            threed.update_blend_enable(enables);
            true
        }
        MacroHleFunctionName::AmpereSetVertexAttribs => {
            let r2 = arg0 as u32;
            let prev = shared.dram_read(0x54c);
            if r2 > 16 || prev > 16 {
                return false;
            }
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            ampere_set_vertex_attribs_fast(r2, prev, args, threed, shared, mode, &mut local_dirty);
            threed.flush_plain_dirty(local_dirty);
            true
        }
        MacroHleFunctionName::AmpereSetVertexBuffers => {
            let r2_a = arg0 as u32;
            let prev_a = shared.dram_read(0x54d);
            let prev_b = shared.dram_read(0x54e);
            let r2_b = args
                .peek_word_at((r2_a as usize).saturating_mul(2))
                .unwrap_or(0) as u32;
            if r2_a > 8 || prev_a > 8 || r2_b > 8 || prev_b > 8 {
                return false;
            }
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            ampere_set_vertex_buffers_fast(
                r2_a,
                prev_a,
                prev_b,
                args,
                threed,
                shared,
                mode,
                &mut local_dirty,
            );
            threed.flush_plain_dirty(local_dirty);
            true
        }
        MacroHleFunctionName::AmpereSetBlendSwizzle => {
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            ampere_set_blend_swizzle_core(arg0, |off, val| {
                threed.write_plain_dirty(off, val, mode, &mut local_dirty);
            });
            threed.flush_plain_dirty(local_dirty);
            true
        }
        MacroHleFunctionName::AmpereSetClearBlitState => {
            let a1 = args.next_word();
            let a2 = args.next_word();
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            threed.write_plain_dirty(0x0FF4, arg0, mode, &mut local_dirty);
            threed.write_plain_dirty(0x0FF8, a1, mode, &mut local_dirty);
            threed.write_plain_dirty(0x15D0, a2, mode, &mut local_dirty);
            threed.write_plain_dirty(0x121C, 0x0FAC_6881, mode, &mut local_dirty);
            threed.write_plain_dirty(0x0E00, 0, mode, &mut local_dirty);
            threed.write_plain_dirty(0x1944, 1, mode, &mut local_dirty);
            threed.write_plain_dirty(0x1A00, 0x1111, mode, &mut local_dirty);
            threed.flush_plain_dirty(local_dirty);
            true
        }
        MacroHleFunctionName::AmpereSetRtControl => {
            let r1 = shared.dram_read(0x53a);
            let mut r4 = arg0 as u32;
            let arg1 = args.next_word() as u32;
            let r3 = arg1 & 0xFF;
            let r2 = (arg1 >> 8) & 0x1FF;
            shared.dram_write(0x538, r4);
            shared.dram_write(0x539, r2);
            if ((r1 >> 8) & 1) != 0 {
                let clamped = if (r1 as i32) <= (r2 as i32) { r1 } else { r2 };
                r4 = (r4 & 0x00FF_FFFF) | ((clamped & 0xFF) << 24);
            }
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            threed.write_plain_dirty(0x0360, r4 as i32, mode, &mut local_dirty);
            threed.write_plain_dirty(0x0364, r3 as i32, mode, &mut local_dirty);
            threed.flush_plain_dirty(local_dirty);
            true
        }
        MacroHleFunctionName::AmpereSetRasterStateFlag => {
            ampere_set_raster_state_flag_core(arg0, shared, |off, val| {
                threed.write_plain_fast(off, val);
            });
            true
        }
        MacroHleFunctionName::AmpereSetRenderEnableFlag => {
            ampere_set_render_enable_flag_core(arg0, shared, |off, val| {
                threed.write_plain_fast(off, val);
            });
            true
        }
        MacroHleFunctionName::AmpereSetScissorEnableAndBounds => {
            let [a1, a2] = args.next_words_2();
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            ampere_set_scissor_enable_and_bounds_core(arg0, a1, a2, shared, |off, val| {
                threed.write_plain_dirty(off, val, mode, &mut local_dirty);
            });
            threed.flush_plain_dirty(local_dirty);
            true
        }
        MacroHleFunctionName::AmpereUpdateMaskedStateFlag => {
            ampere_update_masked_state_flag_core(arg0, shared, |off, val| {
                threed.write_plain_fast(off, val);
            });
            true
        }
        MacroHleFunctionName::AmpereSetClipDistances => {
            let r8 = shared.dram_read(0x52d);
            let r0 = arg0 as u32;
            shared.dram_write(0x52e, r0);
            let r9 = r0 & 1;
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            if r9 == 1 {
                let mut vals = [0u32; 8];
                for (i, slot) in vals.iter_mut().enumerate() {
                    let v = args.next_word() as u32;
                    *slot = v;
                    shared.dram_write(0x52f + i as u32, v);
                }
                if r8 == 0 {
                    for (i, &v) in vals.iter().enumerate() {
                        threed.write_plain_dirty(
                            0x1240 + (i as i32) * 4,
                            v as i32,
                            mode,
                            &mut local_dirty,
                        );
                    }
                }
            }
            if r8 == 0 {
                threed.write_plain_dirty(0x0208, r9 as i32, mode, &mut local_dirty);
            }
            threed.flush_plain_dirty(local_dirty);
            true
        }
        MacroHleFunctionName::AmpereUpdateTscCache => {
            let d0 = shared.dram_read(0x548);
            let d1 = shared.dram_read(0x549);
            let d2 = shared.dram_read(0x54a);
            let a0 = arg0 as u32;
            let a1 = args.next_word() as u32;
            let a2 = args.next_word() as u32;
            if ((d0 ^ a0) | (d1 ^ a1) | (d2 ^ a2)) != 0 {
                shared.dram_write(0x548, a0);
                shared.dram_write(0x549, a1);
                shared.dram_write(0x54a, a2);
                let handled = threed.try_write_fast(0x12C8, 0x19);
                debug_assert!(handled);
            }
            true
        }
        MacroHleFunctionName::AmpereSetRenderEnableCondition => {
            threed.write_plain_fast(RENDER_ENABLE_CONDITION_OFFSET, arg0);
            true
        }
        MacroHleFunctionName::AmpereUnbindShaderProgram => {
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            ampere_unbind_shader_program_core(arg0, shared, |off, val| {
                threed.write_plain_dirty(off, val, mode, &mut local_dirty);
            });
            threed.flush_plain_dirty(local_dirty);
            true
        }
        MacroHleFunctionName::ConditionalRenderCompare => {
            let addr_hi = args.next_word();
            let addr_lo = args.next_word();
            let condition = match arg0 {
                0 => 4,
                1 => 3,
                other => other,
            };
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            threed.write_plain_dirty(
                RENDER_ENABLE_ADDRESS_HIGH_OFFSET,
                addr_hi,
                mode,
                &mut local_dirty,
            );
            threed.write_plain_dirty(
                RENDER_ENABLE_ADDRESS_LOW_OFFSET,
                addr_lo,
                mode,
                &mut local_dirty,
            );
            threed.write_plain_dirty(
                RENDER_ENABLE_CONDITION_OFFSET,
                condition,
                mode,
                &mut local_dirty,
            );
            threed.flush_plain_dirty(local_dirty);
            true
        }
        MacroHleFunctionName::BindShaderProgram => {
            let scratch_offset = SHADER_ID_SCRATCH_OFFSET + arg0 * 4;
            let last_id = threed.read(scratch_offset);
            if let Some(peeked) = args.peek_word() {
                if peeked == last_id {
                    args.skip(4);
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// Executes subchannel-0 UBO-bind / shader-bind HLE macros using only
/// [`ThreeDClass`] and [`PacketFastDeps`] (`MemoryManager`, `BufferManager`,
/// `BufferCache`), avoiding locking texture/shader/support-buffer deps.
///
/// Returns `true` if `function_name` was handled here.
pub fn try_execute_ubo_bind_args<R: Renderer + 'static, D: PacketFastDeps>(
    function_name: MacroHleFunctionName,
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    shared: &mut Mme2SharedState,
    fast_deps: &mut D,
) -> bool
where
    R::Program: 'static,
{
    match function_name {
        MacroHleFunctionName::BindUniformBuffer => {
            let slot = args.next_word();
            let low = args.next_word() as u32;
            let packed = args.next_word() as u32;
            let stage = (arg0 & 7) as usize;
            let bind_val = 1 | (slot.wrapping_add(3) << 4);
            let (mm, bm, bc, _) = fast_deps.get();
            threed.select_and_bind_uniform_buffer(
                stage,
                bind_val,
                (packed >> 12) as i32,
                packed & 0xFF,
                low,
                mm,
                bm,
                bc,
            );
            true
        }
        MacroHleFunctionName::AmpereBindUniformBuffer => {
            let mut r5 = arg0 as u32;
            let r4 = args.next_word() as u32;
            let r3 = args.next_word() as u32;
            let r2 = args.next_word() as u32;
            if (r5 as i32) >= 8 {
                let r0_old = 0x520_u32.wrapping_add(r5);
                let r1 = 0x480_u32 | ((r5 & 3) << 5) | ((r4 & 0xF) << 1);
                r5 = shared.dram_read(r0_old);
                shared.dram_write(r1, r3);
                shared.dram_write(r1.wrapping_add(1), r2);
            }
            if (r5 as i32) >= 0xF {
                return true;
            }
            let stage = (r5 & 7) as usize;
            let bind_val = 1 | ((r4 as i32).wrapping_add(3) << 4);
            let (mm, bm, bc, _) = fast_deps.get();
            threed.select_and_bind_uniform_buffer(
                stage,
                bind_val,
                (r2 >> 12) as i32,
                r2 & 0xFF,
                r3,
                mm,
                bm,
                bc,
            );
            true
        }
        MacroHleFunctionName::AmpereBindShaderProgram => {
            let r0_arg = arg0 as u32;
            let r2_base = r0_arg.wrapping_mul(4);
            let r5_slot = r2_base.wrapping_add(0x500);
            let r8_id = args.next_word() as u32;
            let cached_id = shared.dram_read(r5_slot);
            if r8_id == cached_id {
                return true;
            }
            let enable_mask = shared.dram_read(0x52c);
            let stage_bit = 1_u32 << (r0_arg & 31);
            let r7_prog = args.next_word() as u32;
            let r6_cb = args.next_word() as u32;
            let r5_meta = args.next_word() as u32;

            shared.dram_write(r5_slot, r8_id);
            shared.dram_write(r2_base.wrapping_add(0x501), r7_prog);
            shared.dram_write(r2_base.wrapping_add(0x502), r6_cb);
            shared.dram_write(r2_base.wrapping_add(0x503), r5_meta);

            if (enable_mask & stage_bit) == 0 {
                return true;
            }

            let hw_stage = ((r5_meta >> 24) & 7) as i32;
            let cb_stage = ((r5_meta >> 28) & 7) as usize;
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            let prog_base = (0x805_i32 | (hw_stage << 4)) << 2;
            threed.write_plain_dirty(prog_base, (r7_prog >> 24) as i32, mode, &mut local_dirty);
            threed.write_plain_dirty(prog_base + 4, (r7_prog << 8) as i32, mode, &mut local_dirty);
            threed.write_plain_dirty(
                prog_base + 8,
                ((r5_meta >> 9) & 0x7F) as i32,
                mode,
                &mut local_dirty,
            );

            let (mm, bm, bc, _) = fast_deps.get();
            threed.select_and_bind_uniform_buffer(
                cb_stage,
                0x11,
                0x0001_0000,
                r6_cb >> 24,
                r6_cb << 8,
                mm,
                bm,
                bc,
            );

            let sph_off = (0x803_i32 | (hw_stage << 4)) << 2;
            threed.write_plain_dirty(sph_off, (r5_meta & 0x1FF) as i32, mode, &mut local_dirty);

            let ctrl_off = (0x800_i32 | (hw_stage << 4)) << 2;
            threed.write_plain_dirty(ctrl_off, 1 | (hw_stage << 4), mode, &mut local_dirty);
            threed.flush_plain_dirty(local_dirty);
            true
        }
        MacroHleFunctionName::BindShaderProgram => {
            if !(0..16).contains(&arg0) {
                return false;
            }
            let scratch_offset = SHADER_ID_SCRATCH_OFFSET + arg0 * 4;
            let last_id = threed.read(scratch_offset);
            let id = args.next_word();
            let offset = args.next_word();
            if last_id == id {
                let _ = args.next_word();
                let _ = args.next_word();
                return true;
            }
            if let Ok(stage_idx) = usize::try_from(arg0) {
                threed.set_shader_offset(stage_idx, offset as u32);
            }
            let addr_mask = (0xFFFC_0FFF_u32 as i32) << 2;
            let s0 = scratch_offset & addr_mask;
            let s1 = (SHADER_ADDRESS_SCRATCH_OFFSET + arg0 * 4) & addr_mask;
            threed.write_plain_fast(s0, id);
            threed.write_plain_fast(s1, offset);

            let stage = args.next_word();
            let cb_address = args.next_word() as u32;
            let stage_masked = stage & 0x7F;
            let bind_off =
                (UNIFORM_BUFFER_BIND_VERTEX_OFFSET + (stage_masked << 3) * 4) & addr_mask;
            if (0..5).contains(&stage_masked)
                && bind_off == UNIFORM_BUFFER_BIND_VERTEX_OFFSET + stage_masked * 0x20
            {
                let (mm, bm, bc, _) = fast_deps.get();
                threed.select_and_bind_uniform_buffer(
                    stage_masked as usize,
                    17,
                    65536,
                    cb_address >> 24,
                    cb_address << 8,
                    mm,
                    bm,
                    bc,
                );
            } else {
                threed.update_uniform_buffer_state(65536, cb_address >> 24, cb_address << 8);
                let handled = threed.try_write_fast_with_deps(bind_off, 17, fast_deps);
                debug_assert!(handled);
            }
            true
        }
        _ => false,
    }
}

/// Returns `true` when `function_name` is a non-`SkipFlush` subchannel-0
/// direct draw or clear HLE macro that can execute inline inside
/// [`ThreeDClass::write_packets_with_deps`] given full [`StateUpdaterDeps`].
#[inline]
#[must_use]
pub const fn is_inline_draw_clear_hle(function_name: MacroHleFunctionName) -> bool {
    matches!(
        function_name,
        MacroHleFunctionName::AmpereClearSurfaceLayered
            | MacroHleFunctionName::AmpereDrawArrays
            | MacroHleFunctionName::AmpereDrawMeshTasks
            | MacroHleFunctionName::ClearColor
            | MacroHleFunctionName::ClearDepthStencil
            | MacroHleFunctionName::DrawArrays
            | MacroHleFunctionName::DrawArraysInstanced
            | MacroHleFunctionName::DrawElements
            | MacroHleFunctionName::DrawElementsInstanced
    )
}

/// Executes non-`SkipFlush` subchannel-0 direct draw/clear HLE macros using
/// [`ThreeDClass`] and full [`StateUpdaterDeps`], returning `true` if
/// `function_name` was handled here.
pub fn try_execute_draw_clear_args<R: Renderer + 'static>(
    function_name: MacroHleFunctionName,
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) -> bool
where
    R::Program: 'static,
{
    match function_name {
        MacroHleFunctionName::AmpereClearSurfaceLayered => {
            ampere_clear_surface_layered_args(arg0, args, threed, deps);
            true
        }
        MacroHleFunctionName::AmpereDrawArrays | MacroHleFunctionName::DrawArrays => {
            draw_arrays_args(arg0, args, threed, deps);
            true
        }
        MacroHleFunctionName::AmpereDrawMeshTasks => {
            let first = args.next_word();
            threed.write_full_deps(0x1618, 0, None, deps);
            threed.write_plain_fast(0x0D74, first);
            threed.write_plain_fast(0x0D78, arg0);
            threed.write_full_deps(0x1614, 0, None, deps);
            true
        }
        MacroHleFunctionName::ClearColor => {
            clear_color(arg0, threed, deps);
            true
        }
        MacroHleFunctionName::ClearDepthStencil => {
            clear_depth_stencil(arg0, threed, deps);
            true
        }
        MacroHleFunctionName::DrawArraysInstanced => {
            draw_arrays_instanced_args(arg0, args, threed, deps);
            true
        }
        MacroHleFunctionName::DrawElements => {
            draw_elements_args(arg0, args, threed, deps);
            true
        }
        MacroHleFunctionName::DrawElementsInstanced => {
            draw_elements_instanced_args(arg0, args, threed, deps);
            true
        }
        _ => false,
    }
}

/// Single-dispatch inline subchannel-0 HLE executor for
/// [`ThreeDClass::write_packets_with_deps_va`].
///
/// Replaces multi-stage tier probing with one `match` over `function_name`,
/// shares the burst's hoisted `shadow_mode` and `local_dirty` bitmask across
/// consecutive plain writes and HLE macros, and executes all direct and
/// indirect draw/clear HLE macros inline when `fast_deps.full()` is available.
///
/// Returns `true` if `function_name` was completely handled; when returning
/// `false`, `args` is left untouched so the caller can fall back to the
/// general macro path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_execute_inline_sub0_hle<R: Renderer + 'static, D: PacketDeps<R>>(
    function_name: MacroHleFunctionName,
    first_argument: FifoWord,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    shared: &mut Mme2SharedState,
    fast_deps: &mut D,
    shadow_mode: SetMmeShadowRamControlMode,
    local_dirty: &mut u64,
) -> bool
where
    R::Program: 'static,
{
    let arg0 = first_argument.word;
    match function_name {
        MacroHleFunctionName::AmpereBindUniformBuffer => {
            let mut r5 = arg0 as u32;
            let [r4, r3, r2] = args.next_words_3();
            let (r4, r3, r2) = (r4 as u32, r3 as u32, r2 as u32);
            if (r5 as i32) >= 8 {
                let r0_old = 0x520_u32.wrapping_add(r5);
                let r1 = 0x480_u32 | ((r5 & 3) << 5) | ((r4 & 0xF) << 1);
                r5 = shared.dram_read(r0_old);
                shared.dram_write(r1, r3);
                shared.dram_write(r1.wrapping_add(1), r2);
            }
            if (r5 as i32) >= 0xF {
                return true;
            }
            let stage = (r5 & 7) as usize;
            let slot_raw = r4.wrapping_add(3);
            let bind_val = 1 | ((slot_raw as i32) << 4);
            let index = (slot_raw & 0x1F) as usize;
            let (mm, bm, bc, _) = fast_deps.get();
            threed.select_and_bind_uniform_buffer_enabled_with_mode(
                stage,
                index,
                bind_val,
                (r2 >> 12) as i32,
                r2 & 0xFF,
                r3,
                shadow_mode,
                mm,
                bm,
                bc,
            );
            true
        }
        MacroHleFunctionName::AmpereUpdateUniformBufferState => {
            let size = shared.dram_read(0x543) as i32;
            let addr = shared.dram_read(0x53c_u32.wrapping_add(arg0 as u32));
            threed.update_uniform_buffer_state_with_mode(size, addr >> 24, addr << 8, shadow_mode);
            true
        }
        MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu => {
            let addr = shared.dram_read(0x537);
            threed.update_uniform_buffer_state_full_with_mode(
                0x900,
                addr >> 24,
                addr << 8,
                ((arg0 as u32) << 2) as i32,
                shadow_mode,
            );
            true
        }
        MacroHleFunctionName::AmpereBindShaderProgram => {
            let r0_arg = arg0 as u32;
            let r2_base = r0_arg.wrapping_mul(4);
            let r5_slot = r2_base.wrapping_add(0x500);
            let r8_id = args.next_word() as u32;
            if r8_id == shared.dram_read(r5_slot) {
                return true;
            }
            let enable_mask = shared.dram_read(0x52c);
            let stage_bit = 1_u32 << (r0_arg & 31);
            let [r7_prog, r6_cb, r5_meta] = args.next_words_3();
            let (r7_prog, r6_cb, r5_meta) = (r7_prog as u32, r6_cb as u32, r5_meta as u32);

            shared.dram_write(r5_slot, r8_id);
            shared.dram_write(r2_base.wrapping_add(0x501), r7_prog);
            shared.dram_write(r2_base.wrapping_add(0x502), r6_cb);
            shared.dram_write(r2_base.wrapping_add(0x503), r5_meta);

            if (enable_mask & stage_bit) == 0 {
                return true;
            }

            let hw_stage = ((r5_meta >> 24) & 7) as i32;
            let cb_stage = ((r5_meta >> 28) & 7) as usize;
            let prog_base = (0x805_i32 | (hw_stage << 4)) << 2;
            threed.write_plain_dirty(prog_base, (r7_prog >> 24) as i32, shadow_mode, local_dirty);
            threed.write_plain_dirty(
                prog_base + 4,
                (r7_prog << 8) as i32,
                shadow_mode,
                local_dirty,
            );
            threed.write_plain_dirty(
                prog_base + 8,
                ((r5_meta >> 9) & 0x7F) as i32,
                shadow_mode,
                local_dirty,
            );

            let (mm, bm, bc, _) = fast_deps.get();
            threed.select_and_bind_uniform_buffer_enabled_with_mode(
                cb_stage,
                1,
                0x11,
                0x0001_0000,
                r6_cb >> 24,
                r6_cb << 8,
                shadow_mode,
                mm,
                bm,
                bc,
            );

            let sph_off = (0x803_i32 | (hw_stage << 4)) << 2;
            threed.write_plain_dirty(sph_off, (r5_meta & 0x1FF) as i32, shadow_mode, local_dirty);
            let ctrl_off = (0x800_i32 | (hw_stage << 4)) << 2;
            threed.write_plain_dirty(ctrl_off, 1 | (hw_stage << 4), shadow_mode, local_dirty);
            true
        }
        MacroHleFunctionName::NoOp => true,
        MacroHleFunctionName::AmpereWriteDram1 => {
            let val = args.next_word() as u32;
            shared.dram_write(arg0 as u32, val);
            true
        }
        MacroHleFunctionName::AmpereWriteDram2 => {
            let base = arg0 as u32;
            let [v0, v1] = args.next_words_2();
            shared.dram_write(base, v0 as u32);
            shared.dram_write(base.wrapping_add(1), v1 as u32);
            true
        }
        MacroHleFunctionName::AmpereWriteDramBulk => {
            let header = arg0 as u32;
            let mut addr = header & 0xFFFF;
            let count = ((header >> 16) & 0xFFFF) as usize;
            if let MacroArgs::Slice { words, pos, .. } = args {
                if let Some(end) = pos.checked_add(count) {
                    if let Some(slice) = words.get(*pos..end) {
                        for &val in slice {
                            shared.dram_write(addr, val as u32);
                            addr = addr.wrapping_add(1);
                        }
                        *pos = end;
                        return true;
                    }
                }
            }
            for _ in 0..count {
                let val = args.next_word() as u32;
                shared.dram_write(addr, val);
                addr = addr.wrapping_add(1);
            }
            true
        }
        MacroHleFunctionName::BindUniformBuffer => {
            let [slot, low, packed] = args.next_words_3();
            let (low, packed) = (low as u32, packed as u32);
            let stage = (arg0 & 7) as usize;
            let slot_raw = (slot as u32).wrapping_add(3);
            let bind_val = 1 | ((slot_raw as i32) << 4);
            let index = (slot_raw & 0x1F) as usize;
            let (mm, bm, bc, _) = fast_deps.get();
            threed.select_and_bind_uniform_buffer_enabled_with_mode(
                stage,
                index,
                bind_val,
                (packed >> 12) as i32,
                packed & 0xFF,
                low,
                shadow_mode,
                mm,
                bm,
                bc,
            );
            true
        }
        MacroHleFunctionName::UpdateUniformBufferState => {
            let address = threed.read(UPDATE_CONSTANT_BUFFER_ADDRESSES_BASE + arg0 * 4) as u32;
            let size = threed.read(UPDATE_CONSTANT_BUFFER_SIZES_BASE + arg0 * 4);
            threed.update_uniform_buffer_state_with_mode(
                size,
                address >> 24,
                address << 8,
                shadow_mode,
            );
            true
        }
        MacroHleFunctionName::UpdateUniformBufferStateCbu => {
            let address = threed.read(UPDATE_CONSTANT_BUFFER_ADDRESS_CBU) as u32;
            threed.update_uniform_buffer_state_full_with_mode(
                24320,
                address >> 24,
                address << 8,
                arg0 << 2,
                shadow_mode,
            );
            true
        }
        MacroHleFunctionName::UpdateUniformBufferStateCbuV2 => {
            let address = threed.read(UPDATE_CONSTANT_BUFFER_ADDRESS_CBU) as u32;
            threed.update_uniform_buffer_state_full_with_mode(
                28672,
                address >> 24,
                address << 8,
                arg0 << 2,
                shadow_mode,
            );
            true
        }
        MacroHleFunctionName::AmpereSetVertexAttribs => {
            let r2 = arg0 as u32;
            let prev = shared.dram_read(0x54c);
            if r2 > 16 || prev > 16 {
                return false;
            }
            ampere_set_vertex_attribs_fast(
                r2,
                prev,
                args,
                threed,
                shared,
                shadow_mode,
                local_dirty,
            );
            true
        }
        MacroHleFunctionName::AmpereSetVertexBuffers => {
            let r2_a = arg0 as u32;
            let prev_a = shared.dram_read(0x54d);
            let prev_b = shared.dram_read(0x54e);
            let r2_b = args
                .peek_word_at((r2_a as usize).saturating_mul(2))
                .unwrap_or(0) as u32;
            if r2_a > 8 || prev_a > 8 || r2_b > 8 || prev_b > 8 {
                return false;
            }
            ampere_set_vertex_buffers_fast(
                r2_a,
                prev_a,
                prev_b,
                args,
                threed,
                shared,
                shadow_mode,
                local_dirty,
            );
            true
        }
        MacroHleFunctionName::AmpereSetBlendSwizzle => {
            ampere_set_blend_swizzle_core(arg0, |off, val| {
                threed.write_plain_dirty(off, val, shadow_mode, local_dirty);
            });
            true
        }
        MacroHleFunctionName::AmpereSetClearBlitState => {
            let [a1, a2] = args.next_words_2();
            threed.write_plain_dirty(0x0FF4, arg0, shadow_mode, local_dirty);
            threed.write_plain_dirty(0x0FF8, a1, shadow_mode, local_dirty);
            threed.write_plain_dirty(0x15D0, a2, shadow_mode, local_dirty);
            threed.write_plain_dirty(0x121C, 0x0FAC_6881, shadow_mode, local_dirty);
            threed.write_plain_dirty(0x0E00, 0, shadow_mode, local_dirty);
            threed.write_plain_dirty(0x1944, 1, shadow_mode, local_dirty);
            threed.write_plain_dirty(0x1A00, 0x1111, shadow_mode, local_dirty);
            true
        }
        MacroHleFunctionName::AmpereSetRtControl => {
            let r1 = shared.dram_read(0x53a);
            let mut r4 = arg0 as u32;
            let arg1 = args.next_word() as u32;
            let r3 = arg1 & 0xFF;
            let r2 = (arg1 >> 8) & 0x1FF;
            shared.dram_write(0x538, r4);
            shared.dram_write(0x539, r2);
            if ((r1 >> 8) & 1) != 0 {
                let clamped = if (r1 as i32) <= (r2 as i32) { r1 } else { r2 };
                r4 = (r4 & 0x00FF_FFFF) | ((clamped & 0xFF) << 24);
            }
            threed.write_plain_dirty(0x0360, r4 as i32, shadow_mode, local_dirty);
            threed.write_plain_dirty(0x0364, r3 as i32, shadow_mode, local_dirty);
            true
        }
        MacroHleFunctionName::AmpereSetRasterStateFlag => {
            ampere_set_raster_state_flag_core(arg0, shared, |off, val| {
                threed.write_plain_dirty(off, val, shadow_mode, local_dirty);
            });
            true
        }
        MacroHleFunctionName::AmpereSetRenderEnableFlag => {
            ampere_set_render_enable_flag_core(arg0, shared, |off, val| {
                threed.write_plain_dirty(off, val, shadow_mode, local_dirty);
            });
            true
        }
        MacroHleFunctionName::AmpereSetScissorEnableAndBounds => {
            let [a1, a2] = args.next_words_2();
            ampere_set_scissor_enable_and_bounds_core(arg0, a1, a2, shared, |off, val| {
                threed.write_plain_dirty(off, val, shadow_mode, local_dirty);
            });
            true
        }
        MacroHleFunctionName::AmpereUpdateMaskedStateFlag => {
            ampere_update_masked_state_flag_core(arg0, shared, |off, val| {
                threed.write_plain_dirty(off, val, shadow_mode, local_dirty);
            });
            true
        }
        MacroHleFunctionName::AmpereSetClipDistances => {
            let r8 = shared.dram_read(0x52d);
            let r0 = arg0 as u32;
            shared.dram_write(0x52e, r0);
            let r9 = r0 & 1;
            if r9 == 1 {
                let mut vals = [0u32; 8];
                for (i, slot) in vals.iter_mut().enumerate() {
                    let v = args.next_word() as u32;
                    *slot = v;
                    shared.dram_write(0x52f + i as u32, v);
                }
                if r8 == 0 {
                    for (i, &v) in vals.iter().enumerate() {
                        threed.write_plain_dirty(
                            0x1240 + (i as i32) * 4,
                            v as i32,
                            shadow_mode,
                            local_dirty,
                        );
                    }
                }
            }
            if r8 == 0 {
                threed.write_plain_dirty(0x0208, r9 as i32, shadow_mode, local_dirty);
            }
            true
        }
        MacroHleFunctionName::AmpereUpdateTscCache => {
            let d0 = shared.dram_read(0x548);
            let d1 = shared.dram_read(0x549);
            let d2 = shared.dram_read(0x54a);
            let a0 = arg0 as u32;
            let [a1, a2] = args.next_words_2();
            let (a1, a2) = (a1 as u32, a2 as u32);
            if ((d0 ^ a0) | (d1 ^ a1) | (d2 ^ a2)) != 0 {
                shared.dram_write(0x548, a0);
                shared.dram_write(0x549, a1);
                shared.dram_write(0x54a, a2);
                let handled = threed.try_write_fast(0x12C8, 0x19);
                debug_assert!(handled);
            }
            true
        }
        MacroHleFunctionName::AmpereSetRenderEnableCondition => {
            threed.write_plain_dirty(
                RENDER_ENABLE_CONDITION_OFFSET,
                arg0,
                shadow_mode,
                local_dirty,
            );
            true
        }
        MacroHleFunctionName::AmpereUnbindShaderProgram => {
            ampere_unbind_shader_program_core(arg0, shared, |off, val| {
                threed.write_plain_dirty(off, val, shadow_mode, local_dirty);
            });
            true
        }
        MacroHleFunctionName::ConditionalRenderCompare => {
            let [addr_hi, addr_lo] = args.next_words_2();
            let condition = match arg0 {
                0 => 4,
                1 => 3,
                other => other,
            };
            threed.write_plain_dirty(
                RENDER_ENABLE_ADDRESS_HIGH_OFFSET,
                addr_hi,
                shadow_mode,
                local_dirty,
            );
            threed.write_plain_dirty(
                RENDER_ENABLE_ADDRESS_LOW_OFFSET,
                addr_lo,
                shadow_mode,
                local_dirty,
            );
            threed.write_plain_dirty(
                RENDER_ENABLE_CONDITION_OFFSET,
                condition,
                shadow_mode,
                local_dirty,
            );
            true
        }
        MacroHleFunctionName::UpdateColorMasks => {
            update_color_masks_args(arg0, args, threed);
            true
        }
        MacroHleFunctionName::UpdateBlendState => {
            threed.write_plain_dirty(LOGIC_OP_OFFSET, 0, shadow_mode, local_dirty);
            let mut enables = [0u32; 8];
            for (i, slot) in enables.iter_mut().enumerate() {
                *slot = ((arg0 as u32) >> (i + 8)) & 1;
            }
            threed.update_blend_enable(enables);
            true
        }
        MacroHleFunctionName::BindShaderProgram => {
            if !(0..16).contains(&arg0) {
                return false;
            }
            let scratch_offset = SHADER_ID_SCRATCH_OFFSET + arg0 * 4;
            let last_id = threed.read(scratch_offset);
            let id = args.next_word();
            let offset = args.next_word();
            if last_id == id {
                let _ = args.next_word();
                let _ = args.next_word();
                return true;
            }
            if let Ok(stage_idx) = usize::try_from(arg0) {
                threed.set_shader_offset(stage_idx, offset as u32);
            }
            let addr_mask = (0xFFFC_0FFF_u32 as i32) << 2;
            let s0 = scratch_offset & addr_mask;
            let s1 = (SHADER_ADDRESS_SCRATCH_OFFSET + arg0 * 4) & addr_mask;
            threed.write_plain_dirty(s0, id, shadow_mode, local_dirty);
            threed.write_plain_dirty(s1, offset, shadow_mode, local_dirty);

            let stage = args.next_word();
            let cb_address = args.next_word() as u32;
            let stage_masked = stage & 0x7F;
            let bind_off =
                (UNIFORM_BUFFER_BIND_VERTEX_OFFSET + (stage_masked << 3) * 4) & addr_mask;
            if (0..5).contains(&stage_masked)
                && bind_off == UNIFORM_BUFFER_BIND_VERTEX_OFFSET + stage_masked * 0x20
            {
                let (mm, bm, bc, _) = fast_deps.get();
                threed.select_and_bind_uniform_buffer_with_mode(
                    stage_masked as usize,
                    17,
                    65536,
                    cb_address >> 24,
                    cb_address << 8,
                    shadow_mode,
                    mm,
                    bm,
                    bc,
                );
            } else {
                threed.update_uniform_buffer_state_with_mode(
                    65536,
                    cb_address >> 24,
                    cb_address << 8,
                    shadow_mode,
                );
                let handled = threed.try_write_fast_with_deps(bind_off, 17, fast_deps);
                debug_assert!(handled);
            }
            true
        }
        MacroHleFunctionName::DrawElementsIndirect
        | MacroHleFunctionName::DrawArraysIndirect
        | MacroHleFunctionName::AmpereDrawArraysIndirect
        | MacroHleFunctionName::AmpereDrawMeshTasksIndirect
        | MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount
        | MacroHleFunctionName::MultiDrawElementsIndirectCount
        | MacroHleFunctionName::MultiDrawArraysIndirectCount
        | MacroHleFunctionName::AmpereMultiDrawMeshTasksIndirectCount
        | MacroHleFunctionName::AmpereClearSurfaceLayered
        | MacroHleFunctionName::AmpereDrawArrays
        | MacroHleFunctionName::AmpereDrawMeshTasks
        | MacroHleFunctionName::ClearColor
        | MacroHleFunctionName::ClearDepthStencil
        | MacroHleFunctionName::DrawArrays
        | MacroHleFunctionName::DrawArraysInstanced
        | MacroHleFunctionName::DrawElements
        | MacroHleFunctionName::DrawElementsInstanced => {
            let Some(mut deps) = fast_deps.full() else {
                return false;
            };
            threed.flush_plain_dirty(core::mem::take(local_dirty));
            match function_name {
                MacroHleFunctionName::DrawElementsIndirect => {
                    draw_elements_indirect_args(arg0, args, threed, &mut deps);
                }
                MacroHleFunctionName::DrawArraysIndirect
                | MacroHleFunctionName::AmpereDrawArraysIndirect => {
                    draw_arrays_indirect_args(arg0, args, threed, &mut deps);
                }
                MacroHleFunctionName::AmpereDrawMeshTasksIndirect => {
                    ampere_draw_mesh_tasks_indirect_args(first_argument, args, threed, &mut deps);
                }
                MacroHleFunctionName::MultiDrawElementsIndirectCount
                | MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount => {
                    multi_draw_indirect_count_args(true, arg0, args, threed, &mut deps);
                }
                MacroHleFunctionName::MultiDrawArraysIndirectCount => {
                    multi_draw_indirect_count_args(false, arg0, args, threed, &mut deps);
                }
                MacroHleFunctionName::AmpereMultiDrawMeshTasksIndirectCount => {
                    ampere_multi_draw_mesh_tasks_indirect_count_args(arg0, args, threed, &mut deps);
                }
                MacroHleFunctionName::AmpereClearSurfaceLayered => {
                    ampere_clear_surface_layered_args(arg0, args, threed, &mut deps);
                }
                MacroHleFunctionName::AmpereDrawArrays | MacroHleFunctionName::DrawArrays => {
                    draw_arrays_args(arg0, args, threed, &mut deps);
                }
                MacroHleFunctionName::AmpereDrawMeshTasks => {
                    let first = args.next_word();
                    threed.write_full_deps(0x1618, 0, None, &mut deps);
                    threed.write_plain_fast(0x0D74, first);
                    threed.write_plain_fast(0x0D78, arg0);
                    threed.write_full_deps(0x1614, 0, None, &mut deps);
                }
                MacroHleFunctionName::ClearColor => {
                    clear_color(arg0, threed, &mut deps);
                }
                MacroHleFunctionName::ClearDepthStencil => {
                    clear_depth_stencil(arg0, threed, &mut deps);
                }
                MacroHleFunctionName::DrawArraysInstanced => {
                    draw_arrays_instanced_args(arg0, args, threed, &mut deps);
                }
                MacroHleFunctionName::DrawElements => {
                    draw_elements_args(arg0, args, threed, &mut deps);
                }
                MacroHleFunctionName::DrawElementsInstanced => {
                    draw_elements_instanced_args(arg0, args, threed, &mut deps);
                }
                _ => unreachable!("matched draw/clear arm above"),
            }
            if threed.has_deferred_draws() {
                threed.perform_deferred_draws(&mut deps);
            }
            true
        }
        _ => false,
    }
}

/// Executes a matched HLE macro function directly against the 3D engine and
/// channel dependencies (without Ampere MME2 Data RAM access).
pub fn execute<R: Renderer + 'static>(
    function_name: MacroHleFunctionName,
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let mut dummy_shared = Mme2SharedState::new();
    let arg0 = FifoWord::new(u64::MAX, arg0);
    execute_with_mme2(function_name, arg0, fifo, threed, deps, &mut dummy_shared);
}

/// Executes a matched HLE macro function directly against the 3D engine,
/// channel dependencies, and channel-shared Ampere `MMEv2` Data RAM.
///
/// `first_argument` has the address the argument was read from, if there is one, as
/// some macros have their first argument in the indirect buffer.
pub fn execute_with_mme2<R: Renderer + 'static>(
    function_name: MacroHleFunctionName,
    first_argument: FifoWord,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    let mut args = MacroArgs::from_fifo(fifo);
    execute_with_mme2_args(
        function_name,
        first_argument,
        &mut args,
        threed,
        deps,
        shared,
    );
}

/// Like [`execute_with_mme2`], consuming trailing arguments from a zero-copy
/// [`MacroArgs`] stream.
pub fn execute_with_mme2_args<R: Renderer + 'static>(
    function_name: MacroHleFunctionName,
    first_argument: FifoWord,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    let arg0 = first_argument.word;
    if try_execute_dram_only_args(function_name, arg0, args, shared) {
        return;
    }
    if try_execute_threed_only_args(function_name, arg0, args, threed, shared) {
        return;
    }
    if try_execute_draw_clear_args(function_name, arg0, args, threed, deps) {
        return;
    }
    match function_name {
        MacroHleFunctionName::BindUniformBuffer => {
            let slot = args.next_word();
            let low = args.next_word() as u32;
            let packed = args.next_word() as u32;
            threed.select_and_bind_uniform_buffer(
                (arg0 & 7) as usize,
                1 | (slot.wrapping_add(3) << 4),
                (packed >> 12) as i32,
                packed & 0xFF,
                low,
                deps.memory_manager,
                deps.buffer_manager,
                deps.buffer_cache,
            );
        }
        MacroHleFunctionName::AmpereBindUniformBuffer => {
            let mut r5 = arg0 as u32;
            let r4 = args.next_word() as u32;
            let r3 = args.next_word() as u32;
            let r2 = args.next_word() as u32;
            if (r5 as i32) >= 8 {
                let r0_old = 0x520_u32.wrapping_add(r5);
                let r1 = 0x480_u32 | ((r5 & 3) << 5) | ((r4 & 0xF) << 1);
                r5 = shared.dram_read(r0_old);
                shared.dram_write(r1, r3);
                shared.dram_write(r1.wrapping_add(1), r2);
            }
            if (r5 as i32) >= 0xF {
                return;
            }
            threed.select_and_bind_uniform_buffer(
                (r5 & 7) as usize,
                1 | ((r4 as i32).wrapping_add(3) << 4),
                (r2 >> 12) as i32,
                r2 & 0xFF,
                r3,
                deps.memory_manager,
                deps.buffer_manager,
                deps.buffer_cache,
            );
        }
        MacroHleFunctionName::AmpereBindShaderProgram => {
            let r0_arg = arg0 as u32;
            let r2_base = r0_arg.wrapping_mul(4);
            let r5_slot = r2_base.wrapping_add(0x500);
            let r8_id = args.next_word() as u32;
            if r8_id == shared.dram_read(r5_slot) {
                return;
            }
            let enable_mask = shared.dram_read(0x52c);
            let stage_bit = 1_u32 << (r0_arg & 31);
            let r7_prog = args.next_word() as u32;
            let r6_cb = args.next_word() as u32;
            let r5_meta = args.next_word() as u32;
            shared.dram_write(r5_slot, r8_id);
            shared.dram_write(r2_base.wrapping_add(0x501), r7_prog);
            shared.dram_write(r2_base.wrapping_add(0x502), r6_cb);
            shared.dram_write(r2_base.wrapping_add(0x503), r5_meta);
            if (enable_mask & stage_bit) == 0 {
                return;
            }
            let hw_stage = ((r5_meta >> 24) & 7) as i32;
            let cb_stage = ((r5_meta >> 28) & 7) as usize;
            let mode = threed.shadow_ram_control();
            let mut local_dirty = 0u64;
            let prog_base = (0x805_i32 | (hw_stage << 4)) << 2;
            threed.write_plain_dirty(prog_base, (r7_prog >> 24) as i32, mode, &mut local_dirty);
            threed.write_plain_dirty(prog_base + 4, (r7_prog << 8) as i32, mode, &mut local_dirty);
            threed.write_plain_dirty(
                prog_base + 8,
                ((r5_meta >> 9) & 0x7F) as i32,
                mode,
                &mut local_dirty,
            );
            threed.select_and_bind_uniform_buffer(
                cb_stage,
                0x11,
                0x0001_0000,
                r6_cb >> 24,
                r6_cb << 8,
                deps.memory_manager,
                deps.buffer_manager,
                deps.buffer_cache,
            );
            threed.write_plain_dirty(
                (0x803_i32 | (hw_stage << 4)) << 2,
                (r5_meta & 0x1FF) as i32,
                mode,
                &mut local_dirty,
            );
            threed.write_plain_dirty(
                (0x800_i32 | (hw_stage << 4)) << 2,
                1 | (hw_stage << 4),
                mode,
                &mut local_dirty,
            );
            threed.flush_plain_dirty(local_dirty);
        }
        MacroHleFunctionName::AmpereSetVertexAttribs => {
            let r2 = arg0 as u32;
            let prev = shared.dram_read(0x54c);
            let mut off = 0x1160_u16;
            for _ in 0..(r2 & 0xFFFF) {
                let w0 = args.next_word();
                let w1 = args.next_word();
                threed.write(i32::from(off), w0, None, deps);
                off = off.wrapping_add(4);
                threed.write(i32::from(off), w1, None, deps);
                off = off.wrapping_add(4);
            }
            let rem = prev.wrapping_sub(r2);
            shared.dram_write(0x54c, r2);
            if (rem as i32) > 0 {
                const DISABLED_ATTRIB: i32 = 0x3A40_0040;
                for _ in 0..(rem & 0xFFFF) {
                    threed.write(i32::from(off), DISABLED_ATTRIB, None, deps);
                    off = off.wrapping_add(4);
                    threed.write(i32::from(off), DISABLED_ATTRIB, None, deps);
                    off = off.wrapping_add(4);
                }
            }
        }
        MacroHleFunctionName::AmpereSetVertexBuffers => {
            let r2_a = arg0 as u32;
            let prev_a = shared.dram_read(0x54d);
            let mut off = 0x1C00_u16;
            for _ in 0..(r2_a & 0xFFFF) {
                let w0 = args.next_word();
                let w1 = args.next_word();
                threed.write(i32::from(off), w0, None, deps);
                off = off.wrapping_add(16);
                threed.write(i32::from(off), w1, None, deps);
                off = off.wrapping_add(16);
            }
            let rem_a = prev_a.wrapping_sub(r2_a);
            shared.dram_write(0x54d, r2_a);
            if (rem_a as i32) > 0 {
                for _ in 0..(rem_a & 0xFFFF) {
                    threed.write(i32::from(off), 0, None, deps);
                    off = off.wrapping_add(16);
                    threed.write(i32::from(off), 0, None, deps);
                    off = off.wrapping_add(16);
                }
            }

            let r2_b = args.next_word() as u32;
            let prev_b = shared.dram_read(0x54e);
            let mut r0_bits = args.next_word() as u32;
            let mut off_b = 0x1C0C_u16;
            for _ in 0..(r2_b & 0xFFFF) {
                let w0 = args.next_word();
                let w1 = args.next_word();
                threed.write(i32::from(off_b), w0, None, deps);
                off_b = off_b.wrapping_add(16);
                threed.write(i32::from(off_b), w1, None, deps);
                off_b = off_b.wrapping_add(16);
            }
            let mut off_inst = 0x1880_u16;
            for _ in 0..(r2_b & 0xFFFF) {
                threed.write(i32::from(off_inst), (r0_bits & 1) as i32, None, deps);
                off_inst = off_inst.wrapping_add(4);
                threed.write(i32::from(off_inst), ((r0_bits >> 1) & 1) as i32, None, deps);
                off_inst = off_inst.wrapping_add(4);
                r0_bits >>= 2;
            }
            let rem_b = prev_b.wrapping_sub(r2_b);
            shared.dram_write(0x54e, r2_b);
            if (rem_b as i32) > 0 {
                for _ in 0..(rem_b & 0xFFFF) {
                    threed.write(i32::from(off_inst), 0, None, deps);
                    off_inst = off_inst.wrapping_add(4);
                    threed.write(i32::from(off_inst), 0, None, deps);
                    off_inst = off_inst.wrapping_add(4);
                }
            }
        }
        MacroHleFunctionName::BindShaderProgram => {
            bind_shader_program_args(arg0, args, threed, deps);
        }
        MacroHleFunctionName::AmpereDrawMeshTasksIndirect => {
            ampere_draw_mesh_tasks_indirect_args(first_argument, args, threed, deps);
        }
        MacroHleFunctionName::AmpereMultiDrawMeshTasksIndirectCount => {
            ampere_multi_draw_mesh_tasks_indirect_count_args(arg0, args, threed, deps);
        }
        MacroHleFunctionName::DrawArraysIndirect
        | MacroHleFunctionName::AmpereDrawArraysIndirect => {
            draw_arrays_indirect_args(arg0, args, threed, deps);
        }
        MacroHleFunctionName::DrawElementsIndirect => {
            draw_elements_indirect_args(arg0, args, threed, deps);
        }
        MacroHleFunctionName::MultiDrawElementsIndirectCount
        | MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount => {
            multi_draw_indirect_count_args(true, arg0, args, threed, deps);
        }
        MacroHleFunctionName::MultiDrawArraysIndirectCount => {
            multi_draw_indirect_count_args(false, arg0, args, threed, deps);
        }
        MacroHleFunctionName::AmpereDispatchInlineQmd => {
            // Only does something useful on the compute engine, which does not get
            // here. On this one, the macro just writes the same registers.
            let registers = ampere_dispatch_inline_qmd_core_args(arg0, args, shared);
            for (offset, value) in (INLINE_QMD_REGISTERS_START..).step_by(4).zip(registers) {
                threed.write(offset, value, None, deps);
            }
        }
        MacroHleFunctionName::AmpereComputePatchAndScheduleQmd => {
            ampere_compute_patch_and_schedule_qmd_core_args(arg0, args, shared, |offset, value| {
                threed.write(offset, value, None, deps);
            });
        }
        _ => {}
    }
}

/// Core logic for Ampere NVN2 `slot=0x01` (`BindUniformBuffer`), shared with
/// parity unit tests via [`AmpereHleSink`].
#[cfg(test)]
#[inline]
fn ampere_bind_uniform_buffer_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    sink: &mut impl AmpereHleSink,
) {
    let mut r5 = arg0 as u32;
    let r4 = fetch_param(fifo).word as u32;
    let r3 = fetch_param(fifo).word as u32;
    let r2 = fetch_param(fifo).word as u32;

    if (r5 as i32) >= 8 {
        let r0_old = 0x520_u32.wrapping_add(r5);
        let r1 = 0x480_u32 | ((r5 & 3) << 5) | ((r4 & 0xF) << 1);
        r5 = shared.dram_read(r0_old);
        shared.dram_write(r1, r3);
        shared.dram_write(r1.wrapping_add(1), r2);
    }

    if (r5 as i32) >= 0xF {
        return;
    }

    bind_uniform_buffer_core(r5 as i32, r4 as i32, r3 as i32, r2 as i32, sink);
}

/// Selects the uniform buffer at `address_low`, whose size and upper address bits are
/// packed in `size_and_high`, and binds it to `slot` of `stage`. The first three slots
/// are reserved for the driver.
#[inline]
pub(super) fn bind_uniform_buffer_core(
    stage: i32,
    slot: i32,
    address_low: i32,
    size_and_high: i32,
    sink: &mut impl AmpereHleSink,
) {
    let packed = size_and_high as u32;
    sink.set_ub((packed >> 12) as i32, packed & 0xFF, address_low as u32);
    let bind_offset = UNIFORM_BUFFER_BIND_VERTEX_OFFSET + (stage & 7) * 0x20;
    let slot = slot.wrapping_add(3);
    sink.write_reg(bind_offset, 1 | (slot << 4));
}

/// Core logic for Ampere NVN2 `slot=0x0e` (`UpdateUniformBufferState`).
#[inline]
fn ampere_update_uniform_buffer_state<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    shared: &Mme2SharedState,
) {
    let size = shared.dram_read(0x543) as i32;
    let addr = shared.dram_read(0x53c_u32.wrapping_add(arg0 as u32));
    threed.update_uniform_buffer_state(size, addr >> 24, addr << 8);
}

/// Core logic for Ampere NVN2 `slot=0x1b` (`UpdateUniformBufferStateCbu`).
#[inline]
fn ampere_update_uniform_buffer_state_cbu<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    shared: &Mme2SharedState,
) {
    let addr = shared.dram_read(0x537);
    threed.update_uniform_buffer_state_full(
        0x900,
        addr >> 24,
        addr << 8,
        ((arg0 as u32) << 2) as i32,
    );
}

/// Core logic for Ampere NVN2 `slot=0x04` (`BindShaderProgram`).
#[cfg(test)]
#[inline]
fn ampere_bind_shader_program_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    sink: &mut impl AmpereHleSink,
) {
    let r0_arg = arg0 as u32;
    let r2_base = r0_arg.wrapping_mul(4);
    let r5_slot = r2_base.wrapping_add(0x500);
    let r8_id = fetch_param(fifo).word as u32;
    let cached_id = shared.dram_read(r5_slot);
    if r8_id == cached_id {
        return;
    }

    let enable_mask = shared.dram_read(0x52c);
    let stage_bit = 1_u32 << (r0_arg & 31);
    let r7_prog = fetch_param(fifo).word as u32;
    let r6_cb = fetch_param(fifo).word as u32;
    let r5_meta = fetch_param(fifo).word as u32;

    shared.dram_write(r5_slot, r8_id);
    shared.dram_write(r2_base.wrapping_add(0x501), r7_prog);
    shared.dram_write(r2_base.wrapping_add(0x502), r6_cb);
    shared.dram_write(r2_base.wrapping_add(0x503), r5_meta);

    if (enable_mask & stage_bit) == 0 {
        return;
    }

    let hw_stage = ((r5_meta >> 24) & 7) as i32;
    let cb_stage = ((r5_meta >> 28) & 7) as i32;
    let prog_base = (0x805_i32 | (hw_stage << 4)) << 2;
    sink.write_reg(prog_base, (r7_prog >> 24) as i32);
    sink.write_reg(prog_base + 4, (r7_prog << 8) as i32);
    sink.write_reg(prog_base + 8, ((r5_meta >> 9) & 0x7F) as i32);

    sink.set_ub(0x0001_0000, r6_cb >> 24, r6_cb << 8);

    let cb_bind_off = (0x904_i32 | (cb_stage << 3)) << 2;
    sink.write_reg(cb_bind_off, 0x11);

    let sph_off = (0x803_i32 | (hw_stage << 4)) << 2;
    sink.write_reg(sph_off, (r5_meta & 0x1FF) as i32);

    let ctrl_off = (0x800_i32 | (hw_stage << 4)) << 2;
    sink.write_reg(ctrl_off, 1 | (hw_stage << 4));
}

/// Core logic for Ampere NVN2 `slot=0x1d` (`UnbindShaderProgram`).
#[inline]
fn ampere_unbind_shader_program_core(
    arg0: i32,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r3 = arg0 as u32;
    let r1 = r3 & 0xF;
    let enable_mask = shared.dram_read(0x52c);
    shared.dram_write(r1.wrapping_mul(4).wrapping_add(0x500), 0);
    if (enable_mask & (1_u32 << r1)) != 0 {
        let stage = ((r3 >> 4) & 7) as i32;
        emit((0x800_i32 | (stage << 4)) << 2, stage << 4);
    }
}

/// Core logic for Ampere NVN2 `slot=0x6b` (`UpdateMaskedStateFlag`).
#[inline]
fn ampere_update_masked_state_flag_core(
    arg0: i32,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let old = shared.dram_read(0x545);
    let r0_flag = shared.dram_read(0x52d);
    let r3 = arg0 as u32;
    let mask = r3 >> 16;
    let r2 = (old & !mask) | (r3 & mask);
    let r1 = if r0_flag != 0 {
        (r2 >> 8) & 1
    } else {
        let mut out = r2 & 1;
        if ((r2 >> 5) & 1) != 0 {
            out = (r2 >> 4) & 1;
        }
        if ((r2 >> 7) & 1) != 0 {
            out = (r2 >> 6) & 1;
        }
        out
    };
    shared.dram_write(0x545, r2);
    emit(0x11F0, r1 as i32);
}

/// Fast path for Ampere NVN2 `slot=0x4b` (`SetVertexAttribs`) when `r2 <= 16`
/// and `prev <= 16`, batching all written vertex-attrib registers in one
/// increasing plain write.
#[inline(never)]
fn ampere_set_vertex_attribs_fast<R: Renderer + 'static>(
    r2: u32,
    prev: u32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    shared: &mut Mme2SharedState,
    mode: SetMmeShadowRamControlMode,
    local_dirty: &mut u64,
) where
    R::Program: 'static,
{
    const DISABLED_ATTRIB: i32 = 0x3A40_0040;
    let mut words = [DISABLED_ATTRIB; 32];
    let n_active = (r2 as usize) * 2;
    let mut copied = false;
    if let MacroArgs::Slice {
        words: src, pos, ..
    } = args
    {
        if let Some(end) = pos.checked_add(n_active) {
            if let Some(slice) = src.get(*pos..end) {
                words[..n_active].copy_from_slice(slice);
                *pos = end;
                copied = true;
            }
        }
    }
    if !copied {
        for slot in &mut words[..n_active] {
            *slot = args.next_word();
        }
    }
    shared.dram_write(0x54c, r2);
    let total = (r2.max(prev) as usize) * 2;
    if total != 0 {
        threed.write_plain_inc_dirty(0x1160 / 4, &words[..total], mode, local_dirty);
    }
}

/// Core logic for Ampere NVN2 `slot=0x4b` (`SetVertexAttribs`).
#[cfg(test)]
#[inline]
fn ampere_set_vertex_attribs_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r2 = arg0 as u32;
    let prev = shared.dram_read(0x54c);
    let mut off = 0x1160_u16;
    for _ in 0..(r2 & 0xFFFF) {
        let w0 = fetch_param(fifo).word;
        let w1 = fetch_param(fifo).word;
        emit(i32::from(off), w0);
        off = off.wrapping_add(4);
        emit(i32::from(off), w1);
        off = off.wrapping_add(4);
    }
    let rem = prev.wrapping_sub(r2);
    shared.dram_write(0x54c, r2);
    if (rem as i32) > 0 {
        const DISABLED_ATTRIB: i32 = 0x3A40_0040;
        for _ in 0..(rem & 0xFFFF) {
            emit(i32::from(off), DISABLED_ATTRIB);
            off = off.wrapping_add(4);
            emit(i32::from(off), DISABLED_ATTRIB);
            off = off.wrapping_add(4);
        }
    }
}

/// Fast path for Ampere NVN2 `slot=0x4d` (`SetVertexBuffers`) when all slot
/// counts stay within the 16 hardware vertex-buffer slots.
#[inline(never)]
fn ampere_set_vertex_buffers_fast<R: Renderer + 'static>(
    r2_a: u32,
    prev_a: u32,
    prev_b: u32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    shared: &mut Mme2SharedState,
    mode: SetMmeShadowRamControlMode,
    local_dirty: &mut u64,
) where
    R::Program: 'static,
{
    if mode != SetMmeShadowRamControlMode::MethodReplay {
        let n_a = (r2_a as usize) * 2;
        let mut ctrl_words = [0i32; 16];
        for pair in ctrl_words[..n_a].chunks_exact_mut(2) {
            let [w0, w1] = args.next_words_2();
            pair[0] = w0;
            pair[1] = w1;
        }
        shared.dram_write(0x54d, r2_a);
        let ctrl_zero_end = (r2_a.max(prev_a) as usize) * 2;

        let [r2_b_raw, r0_bits_raw] = args.next_words_2();
        let r2_b = r2_b_raw as u32;
        let n_b = (r2_b as usize) * 2;
        let mut div_words = [0i32; 16];
        for pair in div_words[..n_b].chunks_exact_mut(2) {
            let [w0, w1] = args.next_words_2();
            pair[0] = w0;
            pair[1] = w1;
        }
        shared.dram_write(0x54e, r2_b);
        let total_inst = (r2_b.max(prev_b) as usize) * 2;
        threed.write_ampere_vertex_buffers_direct(
            &ctrl_words[..n_a],
            ctrl_zero_end,
            &div_words[..n_b],
            r0_bits_raw as u32,
            n_b,
            total_inst,
            mode,
            local_dirty,
        );
        return;
    }

    let mut off = 0x1C00_i32;
    for _ in 0..r2_a {
        let [w0, w1] = args.next_words_2();
        threed.write_plain_dirty(off, w0, mode, local_dirty);
        off += 16;
        threed.write_plain_dirty(off, w1, mode, local_dirty);
        off += 16;
    }
    shared.dram_write(0x54d, r2_a);
    if prev_a > r2_a {
        for _ in 0..(prev_a - r2_a) {
            threed.write_plain_dirty(off, 0, mode, local_dirty);
            off += 16;
            threed.write_plain_dirty(off, 0, mode, local_dirty);
            off += 16;
        }
    }

    let [r2_b_raw, r0_bits_raw] = args.next_words_2();
    let r2_b = r2_b_raw as u32;
    let mut r0_bits = r0_bits_raw as u32;
    let mut off_b = 0x1C0C_i32;
    for _ in 0..r2_b {
        let [w0, w1] = args.next_words_2();
        threed.write_plain_dirty(off_b, w0, mode, local_dirty);
        off_b += 16;
        threed.write_plain_dirty(off_b, w1, mode, local_dirty);
        off_b += 16;
    }
    let mut inst_words = [0i32; 16];
    let n_inst = (r2_b as usize) * 2;
    for pair in inst_words[..n_inst].chunks_exact_mut(2) {
        pair[0] = (r0_bits & 1) as i32;
        pair[1] = ((r0_bits >> 1) & 1) as i32;
        r0_bits >>= 2;
    }
    shared.dram_write(0x54e, r2_b);
    let total_inst = (r2_b.max(prev_b) as usize) * 2;
    if total_inst != 0 {
        threed.write_plain_inc_dirty(0x1880 / 4, &inst_words[..total_inst], mode, local_dirty);
    }
}

/// Core logic for Ampere NVN2 `slot=0x4d` (`SetVertexBuffers`).
#[cfg(test)]
#[inline]
fn ampere_set_vertex_buffers_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r2_a = arg0 as u32;
    let prev_a = shared.dram_read(0x54d);
    let mut off = 0x1C00_u16;
    for _ in 0..(r2_a & 0xFFFF) {
        let w0 = fetch_param(fifo).word;
        let w1 = fetch_param(fifo).word;
        emit(i32::from(off), w0);
        off = off.wrapping_add(16);
        emit(i32::from(off), w1);
        off = off.wrapping_add(16);
    }
    let rem_a = prev_a.wrapping_sub(r2_a);
    shared.dram_write(0x54d, r2_a);
    if (rem_a as i32) > 0 {
        for _ in 0..(rem_a & 0xFFFF) {
            emit(i32::from(off), 0);
            off = off.wrapping_add(16);
            emit(i32::from(off), 0);
            off = off.wrapping_add(16);
        }
    }

    let r2_b = fetch_param(fifo).word as u32;
    let prev_b = shared.dram_read(0x54e);
    let mut r0_bits = fetch_param(fifo).word as u32;
    let mut off_b = 0x1C0C_u16;
    for _ in 0..(r2_b & 0xFFFF) {
        let w0 = fetch_param(fifo).word;
        let w1 = fetch_param(fifo).word;
        emit(i32::from(off_b), w0);
        off_b = off_b.wrapping_add(16);
        emit(i32::from(off_b), w1);
        off_b = off_b.wrapping_add(16);
    }
    let mut off_inst = 0x1880_u16;
    for _ in 0..(r2_b & 0xFFFF) {
        emit(i32::from(off_inst), (r0_bits & 1) as i32);
        off_inst = off_inst.wrapping_add(4);
        emit(i32::from(off_inst), ((r0_bits >> 1) & 1) as i32);
        off_inst = off_inst.wrapping_add(4);
        r0_bits >>= 2;
    }
    let rem_b = prev_b.wrapping_sub(r2_b);
    shared.dram_write(0x54e, r2_b);
    if (rem_b as i32) > 0 {
        for _ in 0..(rem_b & 0xFFFF) {
            emit(i32::from(off_inst), 0);
            off_inst = off_inst.wrapping_add(4);
            emit(i32::from(off_inst), 0);
            off_inst = off_inst.wrapping_add(4);
        }
    }
}

/// Core logic for Ampere NVN2 `slot=0x49` (`SetRasterStateFlag`).
#[inline]
fn ampere_set_raster_state_flag_core(
    arg0: i32,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let old = shared.dram_read(0x54b);
    let r1 = arg0 as u32;
    shared.dram_write(0x54b, r1);
    if (old | r1) != 0 {
        emit(0x11F4, 0);
    }
}

/// Core logic for Ampere NVN2 `slot=0x2e` (`SetRtControl`).
#[cfg(test)]
#[inline]
fn ampere_set_rt_control_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r1 = shared.dram_read(0x53a);
    let mut r4 = arg0 as u32;
    let arg1 = fetch_param(fifo).word as u32;
    let r3 = arg1 & 0xFF;
    let r2 = (arg1 >> 8) & 0x1FF;
    shared.dram_write(0x538, r4);
    shared.dram_write(0x539, r2);
    if ((r1 >> 8) & 1) != 0 {
        let clamped = if (r1 as i32) <= (r2 as i32) { r1 } else { r2 };
        r4 = (r4 & 0x00FF_FFFF) | ((clamped & 0xFF) << 24);
    }
    emit(0x0360, r4 as i32);
    emit(0x0364, r3 as i32);
}

/// Core logic for Ampere NVN2 `slot=0x67` (`SetRenderEnableFlag`).
#[inline]
fn ampere_set_render_enable_flag_core(
    arg0: i32,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r2 = arg0 as u32;
    let r3 = shared.dram_read(0x54f);
    let mut r1 = r2 & 1;
    if (r3 << 16) != 0 {
        r1 = 1;
    }
    let new_r3 = (r3 & 0x0000_FFFF) | ((r2 & 0xFFFF) << 16);
    shared.dram_write(0x54f, new_r3);
    emit(0x1534, r1 as i32);
}

/// Core logic for Ampere NVN2 `slot=0x68` (`SetScissorEnableAndBounds`).
#[inline]
fn ampere_set_scissor_enable_and_bounds_core(
    arg0: i32,
    arg1: i32,
    arg2: i32,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r0_raw = arg0 as u32;
    let enable = r0_raw & 1;
    let idx = (r0_raw >> 4) & 0xF;
    let r4 = shared.dram_read(0x54f);
    let new_r4 = (r4 & !(1u32 << idx)) | (enable << idx);
    let base_off = 0x2A00_i32 + (idx as i32) * 16;
    emit(base_off, enable as i32);
    emit(base_off + 4, arg1);
    emit(base_off + 8, arg2);
    let out_flag = if (new_r4 & 0xFFFF) == 0 {
        (new_r4 >> 16) & 1
    } else {
        1
    };
    shared.dram_write(0x54f, new_r4);
    emit(0x1534, out_flag as i32);
}

/// Core logic for Ampere NVN2 `slot=0x14` (`SetClipDistances`).
#[cfg(test)]
#[inline]
fn ampere_set_clip_distances_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r8 = shared.dram_read(0x52d);
    let r0 = arg0 as u32;
    shared.dram_write(0x52e, r0);
    let r9 = r0 & 1;
    if r9 == 1 {
        let mut vals = [0u32; 8];
        for (i, slot) in vals.iter_mut().enumerate() {
            let v = fetch_param(fifo).word as u32;
            *slot = v;
            shared.dram_write(0x52f + i as u32, v);
        }
        if r8 == 0 {
            for (i, &v) in vals.iter().enumerate() {
                emit(0x1240 + (i as i32) * 4, v as i32);
            }
        }
    }
    if r8 == 0 {
        emit(0x0208, r9 as i32);
    }
}

/// Core logic for Ampere NVN2 `slot=0x08` (`UpdateTscCache`).
#[cfg(test)]
#[inline]
fn ampere_update_tsc_cache_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let d0 = shared.dram_read(0x548);
    let d1 = shared.dram_read(0x549);
    let d2 = shared.dram_read(0x54a);
    let a0 = arg0 as u32;
    let a1 = fetch_param(fifo).word as u32;
    let a2 = fetch_param(fifo).word as u32;
    if ((d0 ^ a0) | (d1 ^ a1) | (d2 ^ a2)) != 0 {
        shared.dram_write(0x548, a0);
        shared.dram_write(0x549, a1);
        shared.dram_write(0x54a, a2);
        emit(0x12C8, 0x19);
    }
}

/// Core logic for Ampere NVN2 `slot=0x17` (`SetBlendSwizzle`).
#[inline]
fn ampere_set_blend_swizzle_core(arg0: i32, mut emit: impl FnMut(i32, i32)) {
    let r0 = arg0 as u32;
    emit(0x1380, 1);
    emit(0x1384, ((r0 >> 4) & 0xF) as i32);
    emit(0x1388, ((r0 >> 12) & 0xF) as i32);
    emit(0x138C, ((r0 >> 8) & 0xF) as i32);
    emit(0x1390, (r0 & 0xF) as i32);
    emit(0x1598, ((r0 >> 20) & 0xF) as i32);
    emit(0x159C, ((r0 >> 28) & 0xF) as i32);
    emit(0x15A0, ((r0 >> 24) & 0xF) as i32);
    emit(0x15A4, ((r0 >> 16) & 0xF) as i32);
}

/// Core logic for Ampere NVN2 `slot=0x1a` (`SetClearBlitState`).
#[cfg(test)]
#[inline]
fn ampere_set_clear_blit_state_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    mut emit: impl FnMut(i32, i32),
) {
    let a1 = fetch_param(fifo).word;
    let a2 = fetch_param(fifo).word;
    emit(0x0FF4, arg0);
    emit(0x0FF8, a1);
    emit(0x15D0, a2);
    emit(0x121C, 0x0FAC_6881);
    emit(0x0E00, 0);
    emit(0x1944, 1);
    emit(0x1A00, 0x1111);
}

/// Ampere NVN2 `slot=0x06`: clears `layer_count` consecutive surface layers in
/// one batched host clear instead of iterating layer-by-layer in MME2.
fn ampere_clear_surface_layered_args<R: Renderer + 'static>(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let raw_count = args.next_word() as u32;
    let layer_count = if raw_count == 1 {
        1
    } else {
        1 + ((raw_count.wrapping_sub(1)) & 0xFFFF) as i32
    };
    threed.clear(arg0, layer_count, None, deps);
}

/// Single non-indexed draw (`topology, first_vertex, vertex_count`) like Ampere NVN2
/// `slot=0x25`, preserving any guest-configured `BASE_INSTANCE` (`0x1438`).
fn draw_arrays_args<R: Renderer + 'static>(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    const FIRST_INSTANCE_OFFSET: i32 = 0x1438;
    let topology = topology_from_arg(arg0);
    let first_vertex = args.next_word();
    let vertex_count = args.next_word();
    let prev_first_instance = threed.read(FIRST_INSTANCE_OFFSET);
    threed.draw(
        topology,
        vertex_count,
        1,
        0,
        first_vertex,
        prev_first_instance,
        false,
        None,
        deps,
    );
    if prev_first_instance != 0 {
        threed.write_plain_fast(FIRST_INSTANCE_OFFSET, prev_first_instance);
    }
}

/// Core logic for Ampere NVN2 `slot=0x51` (`DrawMeshTasks`): `arg0` tasks
/// starting at the fetched argument.
///
/// Emits the macro's own four register writes instead of calling
/// `ThreeDClass::draw`, whose draws are flagged as having their parameters in a
/// constant buffer and reset the first vertex/instance registers afterwards.
#[cfg(test)]
#[inline]
fn ampere_draw_mesh_tasks_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    mut emit: impl FnMut(i32, i32),
) {
    let first = fetch_param(fifo).word;
    emit(0x1618, 0); // DrawBegin (Points)
    emit(0x0D74, first); // VertexBufferDrawState.First
    emit(0x0D78, arg0); // VertexBufferDrawState.Count
    emit(0x1614, 0); // DrawEnd
}

/// Like Ampere NVN2 `slot=0x51`, for an indirect buffer with the task count, which is the
/// first argument, and the first task.
///
/// If the GPU wrote them, it also is what reads them. That is not possible unless they are
/// next to each other in memory, and only then this waits for the GPU.
fn ampere_draw_mesh_tasks_indirect_args<R: Renderer + 'static>(
    first_argument: FifoWord,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let mut words = [first_argument, args.next_fifo_word()];
    let gpu_va = words[0].gpu_va;
    let is_contiguous = mesh_entries_address(&[words], INDIRECT_MESH_DATA_ENTRY_SIZE).is_some();
    // Most draws are direct ones, with their parameters in the command buffer.
    let in_page = is_contiguous && (gpu_va & 0xFFF) + INDIRECT_MESH_DATA_ENTRY_SIZE <= 0x1000;
    let is_clean_fast = if in_page {
        use crate::engine::threed::threed_class::IndirectPageProbe;
        match threed.probe_indirect_page(
            gpu_va,
            INDIRECT_MESH_DATA_ENTRY_SIZE,
            deps.memory_manager,
            deps.buffer_cache,
        ) {
            IndirectPageProbe::Clean => true,
            IndirectPageProbe::KnownModified { pa } => !deps
                .buffer_cache
                .may_range_be_modified(pa, INDIRECT_MESH_DATA_ENTRY_SIZE),
            IndirectPageProbe::Unknown { pa } => {
                if deps
                    .buffer_cache
                    .may_range_be_modified(pa, INDIRECT_MESH_DATA_ENTRY_SIZE)
                {
                    threed.note_indirect_page_modified(gpu_va, pa, deps.memory_manager);
                    false
                } else {
                    threed.note_indirect_page_clean(
                        gpu_va,
                        pa,
                        deps.memory_manager,
                        deps.buffer_cache,
                    );
                    true
                }
            }
            IndirectPageProbe::Miss => {
                let pa = threed.translate_indirect_cached(deps.memory_manager, gpu_va);
                if pa == PTE_UNMAPPED {
                    true
                } else if deps
                    .buffer_cache
                    .may_range_be_modified(pa, INDIRECT_MESH_DATA_ENTRY_SIZE)
                {
                    threed.note_indirect_page_modified(gpu_va, pa, deps.memory_manager);
                    false
                } else {
                    threed.note_indirect_page_clean(
                        gpu_va,
                        pa,
                        deps.memory_manager,
                        deps.buffer_cache,
                    );
                    true
                }
            }
        }
    } else {
        false
    };
    if !is_clean_fast
        && (!is_contiguous
            || is_modified_cached(threed, gpu_va, INDIRECT_MESH_DATA_ENTRY_SIZE, deps))
    {
        let commands = (is_contiguous && threed.is_mesh_shader_enabled())
            .then(|| indirect_range(gpu_va, INDIRECT_MESH_DATA_ENTRY_SIZE, deps))
            .flatten();
        if let Some(commands) = commands {
            // `DrawBegin` would do this.
            threed.perform_deferred_draws(deps);
            threed.draw_indirect(
                PrimitiveTopology::Points,
                &commands,
                &MultiRange::single(PTE_UNMAPPED, 0),
                1,
                INDIRECT_MESH_DATA_ENTRY_SIZE as i32,
                0,
                IndirectDrawType::DRAW_INDIRECT,
                None,
                deps,
            );
            return;
        }
        read_modified_params(&mut words, deps, flush_range_diag::Site::IndMesh);
    }

    let [count, first] = words;
    threed.write_full_deps(0x1618, 0, None, deps);
    threed.write_plain_fast(0x0D74, first.word);
    threed.write_plain_fast(0x0D78, count.word);
    threed.write_full_deps(0x1614, 0, None, deps);
}

/// Mesh draws from an indirect buffer, as many as another one says: `arg0` is the first
/// draw, followed by the maximum draw count, the words between entries, the draw count,
/// and the entries.
///
/// If the GPU wrote the count or any of the entries, it also is what reads them, under the
/// same conditions as for a single draw. Otherwise all draws share one state update.
fn ampere_multi_draw_mesh_tasks_indirect_count_args<R: Renderer + 'static>(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let max_draw_count = args.next_word();
    let padding_words = args.next_word().max(0) as usize;
    let mut draw_count = [args.next_fifo_word()];
    let draw_count_va = draw_count[0].gpu_va;
    let stride = padding_words as u64 * 4 + INDIRECT_MESH_DATA_ENTRY_SIZE;

    let is_mesh_shader_enabled = threed.is_mesh_shader_enabled();
    // Draws after the first ones would need their numbers compared to the count.
    let may_run_on_gpu =
        is_mesh_shader_enabled && arg0 == 0 && max_draw_count > 0 && i32::try_from(stride).is_ok();
    let is_count_modified = is_modified_cached(threed, draw_count_va, 4, deps);
    if is_count_modified && !may_run_on_gpu {
        read_modified_params(&mut draw_count, deps, flush_range_diag::Site::MultiMesh);
    }

    // Without the count, all entries that there are may be draws.
    let end = if is_count_modified && may_run_on_gpu {
        max_draw_count as u32
    } else {
        (draw_count[0].word as u32).min(max_draw_count as u32)
    };
    let mut entries = Vec::new();
    for _ in (arg0 as u32)..end {
        let (Some(count), Some(first)) = (args.pop_fifo_word(), args.pop_fifo_word()) else {
            break;
        };
        entries.push([count, first]);
        args.skip(padding_words);
    }
    if entries.is_empty() {
        return;
    }

    if may_run_on_gpu {
        let ranges = mesh_entries_address(&entries, stride).and_then(|gpu_va| {
            let size = (entries.len() as u64 - 1) * stride + INDIRECT_MESH_DATA_ENTRY_SIZE;
            if !is_count_modified && !is_modified_cached(threed, gpu_va, size, deps) {
                return None;
            }
            // Creating a buffer may replace others, but not what the ranges refer to.
            let count = indirect_range(draw_count_va, 4, deps)?;
            Some((indirect_range(gpu_va, size, deps)?, count))
        });
        if let Some((commands, count)) = ranges {
            threed.perform_deferred_draws(deps);
            threed.draw_indirect(
                PrimitiveTopology::Points,
                &commands,
                &count,
                entries.len() as i32,
                stride as i32,
                0,
                IndirectDrawType::DRAW_INDIRECT_COUNT,
                None,
                deps,
            );
            return;
        }
        if is_count_modified {
            read_modified_params(&mut draw_count, deps, flush_range_diag::Site::MultiMesh);
            entries.truncate(draw_count[0].word as u32 as usize);
        }
    }

    read_modified_params(
        entries.as_flattened_mut(),
        deps,
        flush_range_diag::Site::MultiMesh,
    );
    if is_mesh_shader_enabled {
        let draws: Vec<(i32, i32)> = entries
            .iter()
            .map(|[count, first]| (first.word, count.word))
            .collect();
        if let Some(&(first, count)) = draws.last() {
            threed.draw_mesh_tasks_batch(&draws, deps);
            // What the macro leaves behind.
            threed.write_plain_fast(0x0D74, first);
            threed.write_plain_fast(0x0D78, count);
        }
        return;
    }
    for [count, first] in entries {
        threed.write_full_deps(0x1618, 0, None, deps);
        threed.write_plain_fast(0x0D74, first.word);
        threed.write_plain_fast(0x0D78, count.word);
        threed.write_full_deps(0x1614, 0, None, deps);
    }
}

/// Like [`ampere_compute_upload_inline_ubo_core`], reading trailing words from a
/// zero-copy [`MacroArgs`] stream.
#[inline]
pub fn ampere_compute_upload_inline_ubo_core_args(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    shared: &Mme2SharedState,
    mut emit_reg: impl FnMut(i32, i32),
    inline_words: &mut Vec<i32>,
) -> u64 {
    let r2 = arg0 as u32;
    let r1 = (r2 >> 3) & 0x1FFF;
    let r0 = r1.wrapping_add(2);
    let data_words = (r1 as usize) * 2;
    let bulk: Option<(u32, u32, &[i32])> = match args {
        MacroArgs::Slice { words, pos, .. } => {
            let words: &[i32] = words;
            pos.checked_add(2 + data_words).and_then(|end| {
                let s = words.get(*pos..end)?;
                *pos = end;
                Some((s[0] as u32, s[1] as u32, &s[2..]))
            })
        }
        MacroArgs::Fifo(_) => None,
    };
    let (addr_hi, addr_lo, bulk_slice) = bulk.map_or_else(
        || (args.next_word() as u32, args.next_word() as u32, None),
        |(hi, lo, slice)| (hi, lo, Some(slice)),
    );

    emit_reg(0x0180, (r0 << 3) as i32);
    emit_reg(0x0184, 1);
    emit_reg(0x0188, addr_hi as i32);
    emit_reg(0x018C, addr_lo as i32);
    emit_reg(0x01B0, 0x41);

    inline_words.clear();
    inline_words.reserve(4 + data_words);
    inline_words.push((r2 >> 16) as i32);
    inline_words.push(shared.dram_read(0x20) as i32);
    inline_words.push(shared.dram_read(0x21) as i32);
    inline_words.push(shared.dram_read(0x22) as i32);
    if let Some(slice) = bulk_slice {
        inline_words.extend_from_slice(slice);
    } else {
        for _ in 0..r1 {
            inline_words.push(args.next_word());
            inline_words.push(args.next_word());
        }
    }

    (u64::from(addr_hi & 0x1_FFFF) << 32) | u64::from(addr_lo)
}

/// Core logic for Ampere NVN2 `slot=0x3d` (`ComputeUploadInlineUbo`):
/// emits the 5 Inline-to-Memory header registers (`0x180..=0x18c`, `0x1b0`) and
/// collects all `[arg0 >> 16, dram[0x20..=0x22], ...2*r1]` inline data words
/// into `inline_words` for a single bulk `load_inline_data_with_caches` upload.
/// Returns the 40-bit destination GPU VA (`((arg1 & 0x1_FFFF) << 32) | arg2`).
#[inline]
pub fn ampere_compute_upload_inline_ubo_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &Mme2SharedState,
    emit_reg: impl FnMut(i32, i32),
    inline_words: &mut Vec<i32>,
) -> u64 {
    let mut args = MacroArgs::from_fifo(fifo);
    ampere_compute_upload_inline_ubo_core_args(arg0, &mut args, shared, emit_reg, inline_words)
}

/// Decoded parameters for Ampere NVN2 `slot=0x44`
/// ([`MacroHleFunctionName::AmpereComputePatchAndScheduleQmd`]).
#[derive(Debug, Clone, Copy)]
pub struct AmperePatchAndScheduleQmd {
    /// First argument word written via I2M to `(target_qmd << 8) | 0x68`.
    pub word0: i32,
    /// Three words (`[arg1, packed_ctrl, arg3]`) written via I2M to
    /// `(target_qmd << 8) | 0xD0`.
    pub tail_words: [i32; 3],
    /// Upper 8 address bits `(target_qmd >> 24) & 0xFF` for both I2M writes.
    pub addr_hi: i32,
    /// Lower 32 address bits `(target_qmd << 8) | 0x68` for the 1-word I2M write.
    pub addr_lo_68: i32,
    /// Lower 32 address bits `(target_qmd << 8) | 0xD0` for the 3-word I2M write.
    pub addr_lo_d0: i32,
    /// QMD pointer `r3` scheduled with `SEND_SIGNALING_PCAS2_B = 3` and saved in
    /// `dram[0x390]`.
    pub schedule_qmd: u32,
    /// QMD pointer `r4` whose dependence counter is decremented with
    /// `SEND_SIGNALING_PCAS2_B = 7`.
    pub target_qmd: u32,
}

/// Decodes the 4 arguments and `dram[0x27]` base pointer for Ampere NVN2
/// `slot=0x44` (`AmpereComputePatchAndScheduleQmd`).
#[inline]
pub fn decode_ampere_compute_patch_and_schedule_qmd_args(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    shared: &Mme2SharedState,
) -> AmperePatchAndScheduleQmd {
    let [a1, a2_raw, a3] = args.next_words_3();
    let a2 = a2_raw as u32;
    let base = shared.dram_read(0x27);
    let r4 = base.wrapping_add((a2 >> 8) & 0xFF);
    let r3 = base.wrapping_add((a2 >> 16) & 0xFF);
    let packed_ctrl = (a2 & 0xFF) | (((a2 >> 24) & 0x7F) << 20) | (((a2 >> 31) & 1) << 30);
    let hi4 = (r4 >> 24) & 0xFF;
    AmperePatchAndScheduleQmd {
        word0: arg0,
        tail_words: [a1, packed_ctrl as i32, a3],
        addr_hi: hi4 as i32,
        addr_lo_68: ((r4 << 8) | 0x68) as i32,
        addr_lo_d0: ((r4 << 8) | 0xD0) as i32,
        schedule_qmd: r3,
        target_qmd: r4,
    }
}

/// Generic register-emitting core for Ampere NVN2 `slot=0x44`
/// (`AmpereComputePatchAndScheduleQmd`), emitting all 18 register writes and
/// updating `dram[0x390] = r3` in exact MME2 instruction order.
#[inline]
pub fn ampere_compute_patch_and_schedule_qmd_core_args(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let p = decode_ampere_compute_patch_and_schedule_qmd_args(arg0, args, shared);
    // 1) I2M write 1 word [a0] to ((r4 << 8) | 0x68).
    emit(0x0180, 4);
    emit(0x0184, 1);
    emit(0x0188, p.addr_hi);
    emit(0x018C, p.addr_lo_68);
    emit(0x01B0, 0x1041);
    emit(0x01B4, p.word0);
    // 2) I2M write 3 words [a1, packed_ctrl, a3] to ((r4 << 8) | 0xD0).
    emit(0x0180, 12);
    emit(0x0184, 1);
    emit(0x0188, p.addr_hi);
    emit(0x018C, p.addr_lo_d0);
    emit(0x01B0, 0x1041);
    emit(0x01B4, p.tail_words[0]);
    emit(0x01B4, p.tail_words[1]);
    emit(0x01B4, p.tail_words[2]);
    // 3) Schedule QMD r3 (action=3), load r4, record r3 in dram[0x390], decrement r4 (action=7).
    emit(0x02B4, p.schedule_qmd as i32);
    emit(0x02C0, 3);
    emit(0x02B4, p.target_qmd as i32);
    shared.dram_write(0x390, p.schedule_qmd);
    emit(0x02C0, 7);
}

#[cfg(test)]
#[inline]
fn ampere_compute_patch_and_schedule_qmd_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    emit: impl FnMut(i32, i32),
) {
    let mut args = MacroArgs::from_fifo(fifo);
    ampere_compute_patch_and_schedule_qmd_core_args(arg0, &mut args, shared, emit);
}

/// First register written by [`ampere_dispatch_inline_qmd_core`]
/// (`NVC7C0_SET_INLINE_QMD_ADDRESS_B`).
pub const INLINE_QMD_REGISTERS_START: i32 = 0x031C;
/// Number of registers written by [`ampere_dispatch_inline_qmd_core`]: the address
/// and the 64 words of the QMD (`NVC7C0_LOAD_INLINE_QMD_DATA(0..63)`).
pub const INLINE_QMD_REGISTER_COUNT: usize = 65;

/// Like [`ampere_dispatch_inline_qmd_core`], reading trailing words from a
/// zero-copy [`MacroArgs`] stream.
#[inline]
pub fn ampere_dispatch_inline_qmd_core_args(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    shared: &Mme2SharedState,
) -> [i32; INLINE_QMD_REGISTER_COUNT] {
    let mut registers = [0i32; INLINE_QMD_REGISTER_COUNT];
    registers[0] = arg0;
    let qmd = &mut registers[1..];

    // Zero here leaves the grid empty, so that nothing is dispatched.
    if shared.dram_read(0x2C) != 0 {
        qmd[12] = shared.dram_read(0x20) as i32;
    }
    qmd[13] = shared.dram_read(0x21) as i32;
    qmd[14] = shared.dram_read(0x22) as i32;
    for (word, address) in qmd[28..32].iter_mut().zip(0x23..) {
        *word = shared.dram_read(address) as i32;
    }

    if let MacroArgs::Slice { words, pos, .. } = args {
        if let Some(end) = pos.checked_add(52) {
            if let Some(s) = words.get(*pos..end) {
                qmd[0..12].copy_from_slice(&s[0..12]);
                qmd[15..28].copy_from_slice(&s[12..25]);
                qmd[32..57].copy_from_slice(&s[25..50]);
                qmd[62..64].copy_from_slice(&s[50..52]);
                *pos = end;
                return registers;
            }
        }
    }

    for word in &mut qmd[0..12] {
        *word = args.next_word();
    }
    for word in &mut qmd[15..28] {
        *word = args.next_word();
    }
    for word in &mut qmd[32..57] {
        *word = args.next_word();
    }
    for word in &mut qmd[62..64] {
        *word = args.next_word();
    }
    registers
}

/// Core logic for Ampere NVN2 `slot=0x3b` (`DispatchInlineQmd`): returns the values
/// of the [`INLINE_QMD_REGISTER_COUNT`] registers from
/// [`INLINE_QMD_REGISTERS_START`] on. Writing the last one starts the dispatch.
///
/// The arguments hold most of the QMD. The grid size and four more words come from
/// data RAM.
#[inline]
pub fn ampere_dispatch_inline_qmd_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &Mme2SharedState,
) -> [i32; INLINE_QMD_REGISTER_COUNT] {
    let mut args = MacroArgs::from_fifo(fifo);
    ampere_dispatch_inline_qmd_core_args(arg0, &mut args, shared)
}

fn fetch_param(fifo: &mut VecDeque<FifoWord>) -> FifoWord {
    fifo.pop_front().unwrap_or_else(|| {
        tracing::warn!(target: "gpu", "Macro attempted to fetch an inexistent argument.");
        FifoWord::new(0, 0)
    })
}

/// Physical address of `[gpu_va, gpu_va + size)`, which has to be within a page, if the GPU
/// wrote something there that did not make it to guest memory yet.
///
/// In contrast to `BufferCache::check_modified_gpu_va`, this does not create a buffer. The
/// parameters of direct draws are in the command buffer, which there should be none for.
#[inline]
fn modified_address<R: Renderer + 'static>(
    gpu_va: u64,
    size: u64,
    deps: &StateUpdaterDeps<'_, R>,
) -> Option<u64> {
    let address = deps.memory_manager.translate(gpu_va);
    (address != PTE_UNMAPPED && deps.buffer_cache.may_range_be_modified(address, size))
        .then_some(address)
}

/// Translates `[gpu_va, gpu_va + size)` (`0 < size <= PAGE_SIZE`) to a single
/// contiguous physical address when the range stays within one 4 KiB page OR
/// crosses a 4 KiB page boundary whose two pages are physically contiguous.
///
/// Reuses `threed`'s 1-entry indirect-draw 4 KiB page cache so consecutive
/// draws on the same page avoid GPU page-table walks, and keeps 4 KiB
/// page-straddling indirect structs on the GPU `draw_indirect` path instead of
/// stalling on per-word CPU `flush_range` readbacks.
#[inline]
fn translate_contiguous_indirect_cached<R: Renderer + 'static>(
    threed: &mut ThreeDClass<R>,
    gpu_va: u64,
    size: u64,
    deps: &StateUpdaterDeps<'_, R>,
) -> Option<u64>
where
    R::Program: 'static,
{
    if gpu_va == u64::MAX {
        return None;
    }
    let pa_start = threed.translate_indirect_cached(deps.memory_manager, gpu_va);
    if pa_start == PTE_UNMAPPED {
        return None;
    }
    if gpu_va % PAGE_SIZE <= PAGE_SIZE - size {
        return Some(pa_start);
    }
    let pa_last =
        threed.translate_indirect_cached(deps.memory_manager, gpu_va.wrapping_add(size - 1));
    (pa_last != PTE_UNMAPPED && pa_last == pa_start.wrapping_add(size - 1)).then_some(pa_start)
}

/// Like [`modified_address`], reusing `threed`'s 1-entry indirect-draw 4 KiB
/// page cache so consecutive direct draws on the same pushbuffer page avoid
/// re-walking GPU page tables.
#[inline]
fn modified_address_cached<R: Renderer + 'static>(
    threed: &mut ThreeDClass<R>,
    gpu_va: u64,
    size: u64,
    deps: &StateUpdaterDeps<'_, R>,
) -> Option<u64>
where
    R::Program: 'static,
{
    let address = threed.translate_indirect_cached(deps.memory_manager, gpu_va);
    (address != PTE_UNMAPPED && deps.buffer_cache.may_range_be_modified(address, size))
        .then_some(address)
}

/// Like [`modified_address_cached`], for a range that may have several pages. It only matters
/// whether there is anything the GPU wrote.
fn is_modified_cached<R: Renderer + 'static>(
    threed: &mut ThreeDClass<R>,
    gpu_va: u64,
    size: u64,
    deps: &StateUpdaterDeps<'_, R>,
) -> bool
where
    R::Program: 'static,
{
    let end = gpu_va.saturating_add(size);
    let mut start = gpu_va;
    while start < end {
        let page_end = (start | (PAGE_SIZE - 1)).saturating_add(1).min(end);
        if modified_address_cached(threed, start, page_end - start, deps).is_some() {
            return true;
        }
        start = page_end;
    }
    false
}

/// Returns `[gpu_va, gpu_va + size)` in physical memory, with a buffer for it, if the host
/// can read the parameters of draws from there.
///
/// That takes one contiguous range. The buffers that stitch several of them together are
/// copies, which do not follow what shaders write to the originals.
fn indirect_range<R: Renderer + 'static>(
    gpu_va: u64,
    size: u64,
    deps: &mut StateUpdaterDeps<'_, R>,
) -> Option<MultiRange> {
    let range = deps.memory_manager.get_physical_regions(gpu_va, size);
    if range.count() != 1 || range.is_unmapped() {
        return None;
    }
    deps.buffer_cache
        .create_buffer_from_range(&range, BufferStage::Indirect);
    Some(range)
}

/// Returns the address of indirect mesh draw entries, if each of them is `stride` bytes
/// after the one before in memory, like they are for the macro.
fn mesh_entries_address(entries: &[[FifoWord; 2]], stride: u64) -> Option<u64> {
    let gpu_va = entries.first()?[0].gpu_va;
    let addresses = (0u64..).map(|index| gpu_va.wrapping_add(index.wrapping_mul(stride)));
    entries
        .iter()
        .zip(addresses)
        .all(|([count, first], address)| {
            count.gpu_va == address && first.gpu_va == address.wrapping_add(4)
        })
        .then_some(gpu_va)
}

/// Reads parameters again that the GPU modified, as the command processor does not wait
/// for that for macros which it is told to skip flushes for.
///
/// Consecutive modified parameters mapping to contiguous physical addresses are
/// coalesced into a single `BufferCache::flush_range` call so fallback readbacks
/// do not pay one synchronous GPU round-trip per 32-bit word.
fn read_modified_params<R: Renderer + 'static>(
    params: &mut [FifoWord],
    deps: &StateUpdaterDeps<'_, R>,
    site: flush_range_diag::Site,
) {
    const SIZE: u64 = size_of::<u32>() as u64;
    let diag = flush_range_diag::enabled();
    let mut i = 0;
    while i < params.len() {
        let Some(run_start) = modified_address(params[i].gpu_va, SIZE, deps) else {
            i += 1;
            continue;
        };
        let mut run_end = run_start.wrapping_add(SIZE);
        let mut j = i + 1;
        while j < params.len() {
            let next_pa = deps.memory_manager.translate(params[j].gpu_va);
            if next_pa != PTE_UNMAPPED
                && next_pa == run_end
                && deps.buffer_cache.may_range_be_modified(next_pa, SIZE)
            {
                run_end = run_end.wrapping_add(SIZE);
                j += 1;
            } else {
                break;
            }
        }
        let run_len = ((j - i) as u64) * SIZE;
        let t0 = diag.then(std::time::Instant::now);
        deps.buffer_cache.flush_range(run_start, run_len);
        if let Some(t0) = t0 {
            flush_range_diag::record(
                site,
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        let mut addr = run_start;
        for param in &mut params[i..j] {
            let mut bytes = [0; SIZE as usize];
            deps.memory_manager.physical().read(addr, &mut bytes);
            param.word = i32::from_le_bytes(bytes);
            addr = addr.wrapping_add(SIZE);
        }
        i = j;
    }
}

fn topology_from_arg(raw: i32) -> PrimitiveTopology {
    match raw & 0xFFFF {
        0 => PrimitiveTopology::Points,
        1 => PrimitiveTopology::Lines,
        2 => PrimitiveTopology::LineLoop,
        3 => PrimitiveTopology::LineStrip,
        4 => PrimitiveTopology::Triangles,
        5 => PrimitiveTopology::TriangleStrip,
        6 => PrimitiveTopology::TriangleFan,
        7 => PrimitiveTopology::Quads,
        8 => PrimitiveTopology::QuadStrip,
        9 => PrimitiveTopology::Polygon,
        10 => PrimitiveTopology::LinesAdjacency,
        11 => PrimitiveTopology::LineStripAdjacency,
        12 => PrimitiveTopology::TrianglesAdjacency,
        13 => PrimitiveTopology::TriangleStripAdjacency,
        14 => PrimitiveTopology::Patches,
        _ => PrimitiveTopology::Triangles,
    }
}

fn should_skip_draw<R: Renderer + 'static>(threed: &ThreeDClass<R>, instance_count: i32) -> bool {
    if threed.is_ampere() {
        // Ampere NVN2 MMEv2 macros check `instance_count == 0` directly and
        // do not initialize Maxwell scratch register `0xD1B * 4`.
        instance_count == 0
    } else {
        (threed.read(0xD1B * 4) & instance_count) == 0
    }
}

fn bind_shader_program_args<R: Renderer + 'static>(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let scratch_offset = SHADER_ID_SCRATCH_OFFSET + arg0 * 4;
    let last_id = threed.read(scratch_offset);
    let id = args.next_word();
    let offset = args.next_word();

    if last_id == id {
        let _ = args.next_word();
        let _ = args.next_word();
        return;
    }

    if let Ok(stage_idx) = usize::try_from(arg0) {
        threed.set_shader_offset(stage_idx, offset as u32);
    }

    // Removes overflow on the method address into the increment portion
    // (present in the original macro).
    let addr_mask = (0xFFFC_0FFF_u32 as i32) << 2;

    threed.write(scratch_offset & addr_mask, id, None, deps);
    threed.write(
        (SHADER_ADDRESS_SCRATCH_OFFSET + arg0 * 4) & addr_mask,
        offset,
        None,
        deps,
    );

    let stage = args.next_word();
    let cb_address = args.next_word() as u32;

    threed.update_uniform_buffer_state(65536, cb_address >> 24, cb_address << 8);

    let stage_offset = (stage & 0x7F) << 3;
    threed.write(
        (UNIFORM_BUFFER_BIND_VERTEX_OFFSET + stage_offset * 4) & addr_mask,
        17,
        None,
        deps,
    );
}

fn update_uniform_buffer_state<R: Renderer + 'static>(arg0: i32, threed: &mut ThreeDClass<R>) {
    let address = threed.read(UPDATE_CONSTANT_BUFFER_ADDRESSES_BASE + arg0 * 4) as u32;
    let size = threed.read(UPDATE_CONSTANT_BUFFER_SIZES_BASE + arg0 * 4);
    threed.update_uniform_buffer_state(size, address >> 24, address << 8);
}

fn update_uniform_buffer_state_cbu<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    size: i32,
) {
    let address = threed.read(UPDATE_CONSTANT_BUFFER_ADDRESS_CBU) as u32;
    threed.update_uniform_buffer_state_full(size, address >> 24, address << 8, arg0 << 2);
}

fn update_color_masks_args<R: Renderer + 'static>(
    mut arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
) {
    let mut masks = [0u32; 8];
    let mut index = 0usize;
    for i in 0..4 {
        masks[index] = (arg0 as u32) & 0x1FFF;
        index += 1;
        masks[index] = ((arg0 as u32) >> 16) & 0x1FFF;
        index += 1;
        if i != 3 {
            arg0 = args.next_word();
        }
    }
    threed.update_color_masks(masks);
}

fn clear_color<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let index = (arg0 >> 6) & 0xF;
    let layer_count = threed.read(COLOR_LAYER_COUNT_OFFSET + index * COLOR_STRUCT_SIZE) & 0xFFFF;
    if layer_count > 0 {
        threed.clear(arg0, layer_count, None, deps);
    }
}

fn clear_depth_stencil<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let layer_count = threed.read(ZETA_LAYER_COUNT_OFFSET) & 0xFFFF;
    if layer_count > 0 {
        threed.clear(arg0, layer_count, None, deps);
    }
}

fn draw_arrays_instanced_args<R: Renderer + 'static>(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let topology = topology_from_arg(arg0);
    let count = args.next_word();
    let instance_count = args.next_word();
    let first_vertex = args.next_word();
    let first_instance = args.next_word();

    if should_skip_draw(threed, instance_count) {
        return;
    }

    threed.draw(
        topology,
        count,
        instance_count,
        0,
        first_vertex,
        first_instance,
        false,
        None,
        deps,
    );
}

/// Whether non-indexed draws can take their parameters from a buffer on the host. Otherwise
/// something about them has to be converted, which requires to know them.
fn supports_draw_arrays_indirect<R: Renderer + 'static>(
    threed: &ThreeDClass<R>,
    topology: PrimitiveTopology,
) -> bool {
    let is_native_topology = !matches!(
        topology,
        PrimitiveTopology::LineLoop
            | PrimitiveTopology::Quads
            | PrimitiveTopology::QuadStrip
            | PrimitiveTopology::Polygon
    );
    let draw_state = threed.draw_state();
    is_native_topology && draw_state.vertex_as_compute.is_none() && draw_state.ampere_mesh.is_none()
}

/// Non-indexed draw whose parameters after the topology may be in an indirect buffer.
fn draw_arrays_indirect_args<R: Renderer + 'static>(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let topology = topology_from_arg(arg0);
    if let Some((gpu_va, [count, instance_count, first_vertex, first_instance])) =
        args.take_contiguous_slice::<4>()
    {
        if gpu_va == u64::MAX {
            if should_skip_draw(threed, instance_count) {
                return;
            }
            threed.draw(
                topology,
                count,
                instance_count,
                0,
                first_vertex,
                first_instance,
                false,
                None,
                deps,
            );
            return;
        }
        let t_ind = crate::engine::threed::state_updater::draw_diag::sample_start(
            crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
        );
        let in_page = (gpu_va & 0xFFF) + INDIRECT_DATA_ENTRY_SIZE <= 0x1000;
        let probe = if in_page {
            threed.probe_indirect_page(
                gpu_va,
                INDIRECT_DATA_ENTRY_SIZE,
                deps.memory_manager,
                deps.buffer_cache,
            )
        } else {
            crate::engine::threed::threed_class::IndirectPageProbe::Miss
        };
        if matches!(
            probe,
            crate::engine::threed::threed_class::IndirectPageProbe::Clean
        ) {
            crate::engine::threed::state_updater::draw_diag::sample_end(
                crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                t_ind,
            );
            if should_skip_draw(threed, instance_count) {
                return;
            }
            threed.draw(
                topology,
                count,
                instance_count,
                0,
                first_vertex,
                first_instance,
                false,
                None,
                deps,
            );
            return;
        }
        let (contig_pa, known_mod) = match probe {
            crate::engine::threed::threed_class::IndirectPageProbe::KnownModified { pa } => {
                (Some(pa), true)
            }
            crate::engine::threed::threed_class::IndirectPageProbe::Unknown { pa } => {
                (Some(pa), false)
            }
            crate::engine::threed::threed_class::IndirectPageProbe::Miss
            | crate::engine::threed::threed_class::IndirectPageProbe::Clean => (
                translate_contiguous_indirect_cached(
                    threed,
                    gpu_va,
                    INDIRECT_DATA_ENTRY_SIZE,
                    deps,
                ),
                false,
            ),
        };
        if let Some(address) = contig_pa {
            if supports_draw_arrays_indirect(threed, topology) {
                let resolved = deps
                    .buffer_cache
                    .resolve_modified_indirect_buffer(address, INDIRECT_DATA_ENTRY_SIZE);
                if in_page && !known_mod {
                    if resolved.is_some() {
                        threed.note_indirect_page_modified(gpu_va, address, deps.memory_manager);
                    } else {
                        threed.note_indirect_page_clean(
                            gpu_va,
                            address,
                            deps.memory_manager,
                            deps.buffer_cache,
                        );
                    }
                }
                crate::engine::threed::state_updater::draw_diag::sample_end(
                    crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                    t_ind,
                );
                if let Some(resolved) = resolved {
                    threed.draw_indirect_resolved(
                        topology,
                        &MultiRange::single(address, INDIRECT_DATA_ENTRY_SIZE),
                        &MultiRange::single(PTE_UNMAPPED, 0),
                        1,
                        INDIRECT_DATA_ENTRY_SIZE as i32,
                        0,
                        IndirectDrawType::DRAW_INDIRECT,
                        Some(resolved),
                        None,
                        deps,
                    );
                    return;
                }
                if should_skip_draw(threed, instance_count) {
                    return;
                }
                threed.draw(
                    topology,
                    count,
                    instance_count,
                    0,
                    first_vertex,
                    first_instance,
                    false,
                    None,
                    deps,
                );
                return;
            }
            let is_mod = deps
                .buffer_cache
                .may_range_be_modified(address, INDIRECT_DATA_ENTRY_SIZE);
            if in_page && !known_mod {
                if is_mod {
                    threed.note_indirect_page_modified(gpu_va, address, deps.memory_manager);
                } else {
                    threed.note_indirect_page_clean(
                        gpu_va,
                        address,
                        deps.memory_manager,
                        deps.buffer_cache,
                    );
                }
            }
            crate::engine::threed::state_updater::draw_diag::sample_end(
                crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                t_ind,
            );
            if !is_mod {
                if should_skip_draw(threed, instance_count) {
                    return;
                }
                threed.draw(
                    topology,
                    count,
                    instance_count,
                    0,
                    first_vertex,
                    first_instance,
                    false,
                    None,
                    deps,
                );
                return;
            }
        } else {
            crate::engine::threed::state_updater::draw_diag::sample_end(
                crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                t_ind,
            );
        }
        let mut params = [
            FifoWord::new(gpu_va, count),
            FifoWord::new(gpu_va.wrapping_add(4), instance_count),
            FifoWord::new(gpu_va.wrapping_add(8), first_vertex),
            FifoWord::new(gpu_va.wrapping_add(12), first_instance),
        ];
        read_modified_params(&mut params, deps, flush_range_diag::Site::IndArr);
        let [count, instance_count, first_vertex, first_instance] = params.map(|p| p.word);
        if should_skip_draw(threed, instance_count) {
            return;
        }
        threed.draw(
            topology,
            count,
            instance_count,
            0,
            first_vertex,
            first_instance,
            false,
            None,
            deps,
        );
        return;
    }

    // Vertex count, instance count, first vertex, first instance.
    let mut params = [(); 4].map(|()| args.next_fifo_word());

    let gpu_va = params[0].gpu_va;
    let va_contiguous = gpu_va != u64::MAX
        && (0u64..)
            .zip(&params)
            .all(|(index, param)| param.gpu_va == gpu_va.wrapping_add(index * 4));
    let phys_addr = va_contiguous
        .then(|| {
            translate_contiguous_indirect_cached(threed, gpu_va, INDIRECT_DATA_ENTRY_SIZE, deps)
        })
        .flatten();
    if let Some(address) = phys_addr {
        if supports_draw_arrays_indirect(threed, topology) {
            if let Some(resolved) = deps
                .buffer_cache
                .resolve_modified_indirect_buffer(address, INDIRECT_DATA_ENTRY_SIZE)
            {
                threed.draw_indirect_resolved(
                    topology,
                    &MultiRange::single(address, INDIRECT_DATA_ENTRY_SIZE),
                    &MultiRange::single(PTE_UNMAPPED, 0),
                    1,
                    INDIRECT_DATA_ENTRY_SIZE as i32,
                    0,
                    IndirectDrawType::DRAW_INDIRECT,
                    Some(resolved),
                    None,
                    deps,
                );
                return;
            }
        } else if deps
            .buffer_cache
            .may_range_be_modified(address, INDIRECT_DATA_ENTRY_SIZE)
        {
            read_modified_params(&mut params, deps, flush_range_diag::Site::IndArr);
        }
    } else if gpu_va != u64::MAX {
        read_modified_params(&mut params, deps, flush_range_diag::Site::IndArr);
    }

    let [count, instance_count, first_vertex, first_instance] = params.map(|param| param.word);
    if should_skip_draw(threed, instance_count) {
        return;
    }
    threed.draw(
        topology,
        count,
        instance_count,
        0,
        first_vertex,
        first_instance,
        false,
        None,
        deps,
    );
}

fn draw_elements_args<R: Renderer + 'static>(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let topology = topology_from_arg(arg0);
    let index_address_high = args.next_word();
    let index_address_low = args.next_word();
    let index_type = args.next_word();
    let index_count = args.next_word();

    threed.update_index_buffer(
        index_address_high as u32,
        index_address_low as u32,
        index_type as u32,
    );

    let first_vertex = threed.read(FIRST_VERTEX_OFFSET);
    threed.draw(
        topology,
        index_count,
        1,
        0,
        first_vertex,
        0,
        true,
        None,
        deps,
    );
}

fn draw_elements_instanced_args<R: Renderer + 'static>(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let topology = topology_from_arg(arg0);
    let count = args.next_word();
    let instance_count = args.next_word();
    let first_index = args.next_word();
    let first_vertex = args.next_word();
    let first_instance = args.next_word();

    if should_skip_draw(threed, instance_count) {
        return;
    }

    threed.draw(
        topology,
        count,
        instance_count,
        first_index,
        first_vertex,
        first_instance,
        true,
        None,
        deps,
    );
}

fn draw_elements_indirect_args<R: Renderer + 'static>(
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let topology = topology_from_arg(arg0);
    if let Some((
        gpu_va,
        [
            count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
        ],
    )) = args.take_contiguous_slice::<5>()
    {
        if gpu_va == u64::MAX {
            if should_skip_draw(threed, instance_count) {
                return;
            }
            threed.draw(
                topology,
                count,
                instance_count,
                first_index,
                first_vertex,
                first_instance,
                true,
                None,
                deps,
            );
            return;
        }
        let t_ind = crate::engine::threed::state_updater::draw_diag::sample_start(
            crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
        );
        let in_page = (gpu_va & 0xFFF) + INDIRECT_INDEXED_DATA_ENTRY_SIZE <= 0x1000;
        let probe = if in_page {
            threed.probe_indirect_page(
                gpu_va,
                INDIRECT_INDEXED_DATA_ENTRY_SIZE,
                deps.memory_manager,
                deps.buffer_cache,
            )
        } else {
            crate::engine::threed::threed_class::IndirectPageProbe::Miss
        };
        if matches!(
            probe,
            crate::engine::threed::threed_class::IndirectPageProbe::Clean
        ) {
            crate::engine::threed::state_updater::draw_diag::sample_end(
                crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                t_ind,
            );
            if should_skip_draw(threed, instance_count) {
                return;
            }
            threed.draw(
                topology,
                count,
                instance_count,
                first_index,
                first_vertex,
                first_instance,
                true,
                None,
                deps,
            );
            return;
        }
        let (contig_pa, known_mod) = match probe {
            crate::engine::threed::threed_class::IndirectPageProbe::KnownModified { pa } => {
                (Some(pa), true)
            }
            crate::engine::threed::threed_class::IndirectPageProbe::Unknown { pa } => {
                (Some(pa), false)
            }
            crate::engine::threed::threed_class::IndirectPageProbe::Miss
            | crate::engine::threed::threed_class::IndirectPageProbe::Clean => (
                translate_contiguous_indirect_cached(
                    threed,
                    gpu_va,
                    INDIRECT_INDEXED_DATA_ENTRY_SIZE,
                    deps,
                ),
                false,
            ),
        };
        if let Some(address) = contig_pa {
            let resolved = deps
                .buffer_cache
                .resolve_modified_indirect_buffer(address, INDIRECT_INDEXED_DATA_ENTRY_SIZE);
            if in_page && !known_mod {
                if resolved.is_some() {
                    threed.note_indirect_page_modified(gpu_va, address, deps.memory_manager);
                } else {
                    threed.note_indirect_page_clean(
                        gpu_va,
                        address,
                        deps.memory_manager,
                        deps.buffer_cache,
                    );
                }
            }
            crate::engine::threed::state_updater::draw_diag::sample_end(
                crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
                t_ind,
            );
            if let Some(resolved) = resolved {
                let index_count = first_index.wrapping_add(count);
                let indirect_range = MultiRange::single(address, INDIRECT_INDEXED_DATA_ENTRY_SIZE);
                let param_range = MultiRange::single(PTE_UNMAPPED, 0);

                threed.draw_indirect_resolved(
                    topology,
                    &indirect_range,
                    &param_range,
                    1,
                    INDIRECT_INDEXED_DATA_ENTRY_SIZE as i32,
                    index_count,
                    IndirectDrawType::DRAW_INDEXED_INDIRECT,
                    Some(resolved),
                    None,
                    deps,
                );
                return;
            }
            if should_skip_draw(threed, instance_count) {
                return;
            }
            threed.draw(
                topology,
                count,
                instance_count,
                first_index,
                first_vertex,
                first_instance,
                true,
                None,
                deps,
            );
            return;
        }
        crate::engine::threed::state_updater::draw_diag::sample_end(
            crate::engine::threed::state_updater::draw_diag::IND_RESOLVE,
            t_ind,
        );
        let mut params = [
            FifoWord::new(gpu_va, count),
            FifoWord::new(gpu_va.wrapping_add(4), instance_count),
            FifoWord::new(gpu_va.wrapping_add(8), first_index),
            FifoWord::new(gpu_va.wrapping_add(12), first_vertex),
            FifoWord::new(gpu_va.wrapping_add(16), first_instance),
        ];
        read_modified_params(&mut params, deps, flush_range_diag::Site::IndElem);
        let [
            count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
        ] = params.map(|p| p.word);
        if should_skip_draw(threed, instance_count) {
            return;
        }
        threed.draw(
            topology,
            count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
            true,
            None,
            deps,
        );
        return;
    }

    // Index count, instance count, first index, first vertex, first instance.
    let mut params = [(); 5].map(|()| args.next_fifo_word());

    let gpu_va = params[0].gpu_va;
    let va_contiguous = gpu_va != u64::MAX
        && (0u64..)
            .zip(&params)
            .all(|(index, param)| param.gpu_va == gpu_va.wrapping_add(index * 4));
    let phys_addr = va_contiguous
        .then(|| {
            translate_contiguous_indirect_cached(
                threed,
                gpu_va,
                INDIRECT_INDEXED_DATA_ENTRY_SIZE,
                deps,
            )
        })
        .flatten();
    if let Some(address) = phys_addr {
        if let Some(resolved) = deps
            .buffer_cache
            .resolve_modified_indirect_buffer(address, INDIRECT_INDEXED_DATA_ENTRY_SIZE)
        {
            let index_count = params[2].word.wrapping_add(params[0].word);
            let indirect_range = MultiRange::single(address, INDIRECT_INDEXED_DATA_ENTRY_SIZE);
            let param_range = MultiRange::single(PTE_UNMAPPED, 0);

            threed.draw_indirect_resolved(
                topology,
                &indirect_range,
                &param_range,
                1,
                INDIRECT_INDEXED_DATA_ENTRY_SIZE as i32,
                index_count,
                IndirectDrawType::DRAW_INDEXED_INDIRECT,
                Some(resolved),
                None,
                deps,
            );
            return;
        }
    } else if gpu_va != u64::MAX {
        read_modified_params(&mut params, deps, flush_range_diag::Site::IndElem);
    }

    let [
        count,
        instance_count,
        first_index,
        first_vertex,
        first_instance,
    ] = params.map(|param| param.word);
    if should_skip_draw(threed, instance_count) {
        return;
    }

    threed.draw(
        topology,
        count,
        instance_count,
        first_index,
        first_vertex,
        first_instance,
        true,
        None,
        deps,
    );
}

/// Draws from an indirect buffer, as many as a parameter buffer says.
///
/// The maximum draw count and the words between entries can be anything, so there are at
/// most as many draws as there are entries among the arguments.
fn multi_draw_indirect_count_args<R: Renderer + 'static>(
    indexed: bool,
    arg0: i32,
    args: &mut MacroArgs<'_>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let arg1 = args.next_word();
    let arg2 = args.next_word();
    let arg3 = args.next_word();

    let start_draw = arg0;
    let end_draw = arg1;
    let topology = topology_from_arg(arg2);
    let padding_words = arg3.max(0) as usize;
    let (entry_size, draw_type) = if indexed {
        (
            INDIRECT_INDEXED_DATA_ENTRY_SIZE,
            IndirectDrawType::DRAW_INDEXED_INDIRECT_COUNT,
        )
    } else {
        (
            INDIRECT_DATA_ENTRY_SIZE,
            IndirectDrawType::DRAW_INDIRECT_COUNT,
        )
    };
    let stride = padding_words as u64 * 4 + entry_size;

    let parameter_buffer_gpu_va = args.next_fifo_word().gpu_va;
    let mut max_draw_count = end_draw.saturating_sub(start_draw);

    if start_draw != 0 {
        let t0 = flush_range_diag::enabled().then(std::time::Instant::now);
        let bytes = deps
            .memory_manager
            .get_span(parameter_buffer_gpu_va, 4, true);
        if let Some(t0) = t0 {
            flush_range_diag::record(
                flush_range_diag::Site::MultiDraw,
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }
        let draw_count = if bytes.len() >= 4 {
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        } else {
            0
        };
        if (draw_count as u32) <= (start_draw as u32) {
            max_draw_count = 0;
        } else {
            max_draw_count =
                ((max_draw_count as u32).min((draw_count as u32) - (start_draw as u32))) as i32;
        }
    }

    // There is no padding after the last entry.
    let entry_words = (entry_size / 4) as usize;
    let entry_count = (args.remaining() + padding_words) / (entry_words + padding_words);
    max_draw_count = max_draw_count.min(i32::try_from(entry_count).unwrap_or(i32::MAX));

    let Some(host_stride) = i32::try_from(stride).ok().filter(|_| max_draw_count > 0) else {
        args.clear();
        return;
    };

    let mut indirect_buffer_gpu_va = 0u64;
    let mut index_count = 0i32;

    for i in 0..max_draw_count {
        let count = args.next_fifo_word();
        let _instance_count = args.next_word();
        let first_index = args.next_word();
        let _first_instance = args.next_word();
        if indexed {
            let _first_vertex = args.next_word();
        }

        if i == 0 {
            indirect_buffer_gpu_va = count.gpu_va;
        }

        index_count = index_count.max(count.word.wrapping_add(first_index));

        if i != max_draw_count - 1 {
            args.skip(padding_words);
        }
    }

    let indirect_buffer_size = (max_draw_count as u64 - 1) * stride + entry_size;
    let indirect_range = deps.buffer_cache.translate_and_create_multi_buffers(
        deps.memory_manager,
        indirect_buffer_gpu_va,
        indirect_buffer_size,
        crate::memory::BufferStage::Indirect,
    );
    let param_range = deps.buffer_cache.translate_and_create_multi_buffers(
        deps.memory_manager,
        parameter_buffer_gpu_va,
        4,
        crate::memory::BufferStage::Indirect,
    );

    threed.draw_indirect(
        topology,
        &indirect_range,
        &param_range,
        max_draw_count,
        host_stride,
        index_count,
        draw_type,
        None,
        deps,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::mme::macro_hle_probe::probe_mme2;
    use crate::engine::mme::macro_hle_table::try_get_ampere_macro_hle_function;
    use crate::engine::mme::{Mme2Target, execute_mme2};
    use ryujinx_graphics_device::IDeviceState;
    use ryujinx_graphics_gal::Capabilities;

    #[derive(Default)]
    struct RecState {
        writes: Vec<(i32, i32)>,
    }

    impl IDeviceState for RecState {
        fn read(&self, _offset: i32) -> i32 {
            0
        }
        fn write(&mut self, offset: i32, data: i32) {
            self.writes.push((offset, data));
        }
    }

    impl Mme2Target for RecState {}

    impl AmpereHleSink for RecState {
        fn set_ub(&mut self, size: i32, addr_high: u32, addr_low: u32) {
            self.write(0x2380, size);
            self.write(0x2384, addr_high as i32);
            self.write(0x2388, addr_low as i32);
        }
        fn write_reg(&mut self, offset: i32, value: i32) {
            self.write(offset, value);
        }
    }

    fn words_to_i32(words: &[u32]) -> Vec<i32> {
        words.iter().map(|&w| w as i32).collect()
    }

    fn make_fifo(args: &[u32]) -> VecDeque<FifoWord> {
        args.iter()
            .map(|&w| FifoWord::new(u64::MAX, w as i32))
            .collect()
    }

    fn assert_ampere_parity(
        name: &str,
        expected_fn: MacroHleFunctionName,
        words: &[u32],
        init_dram: &[(u32, u32)],
        arg0: u32,
        rest_args: &[u32],
        run_hle: impl FnOnce(i32, &mut VecDeque<FifoWord>, &mut Mme2SharedState, &mut RecState),
    ) {
        let code = words_to_i32(words);
        let caps = Capabilities::default();
        assert_eq!(
            try_get_ampere_macro_hle_function(&code, &caps),
            Some(expected_fn),
            "{name}: hash table mismatch"
        );
        let is_draw = expected_fn == MacroHleFunctionName::AmpereDrawMeshTasksIndirect;
        assert_eq!(probe_mme2(&code), is_draw.then_some(expected_fn), "{name}");

        let mut dram = vec![0; crate::engine::mme::mme2_interpreter::MME2_DRAM_COUNT];
        for &(idx, val) in init_dram {
            dram[idx as usize] = val;
        }
        crate::engine::mme::macro_jit::tests::assert_mme2_parity(
            name,
            &crate::engine::mme::macro_jit::tests::Setup {
                code: &code,
                start: 0,
                dram: &dram,
                arg0: arg0 as i32,
                args: &words_to_i32(rest_args),
                has_memory: false,
            },
        );

        let mut shared_interp = Mme2SharedState::new();
        let mut shared_hle = Mme2SharedState::new();
        for &(idx, val) in init_dram {
            shared_interp.dram_write(idx, val);
            shared_hle.dram_write(idx, val);
        }

        let mut st_interp = RecState::default();
        let mut fifo_interp = make_fifo(rest_args);
        execute_mme2(
            &code,
            0,
            arg0 as i32,
            &mut fifo_interp,
            &mut shared_interp,
            &mut st_interp,
            None,
            None,
        );

        let mut st_hle = RecState::default();
        let mut fifo_hle = make_fifo(rest_args);
        run_hle(arg0 as i32, &mut fifo_hle, &mut shared_hle, &mut st_hle);

        assert_eq!(
            st_hle.writes, st_interp.writes,
            "{name}: register writes diverged (arg0={arg0:#x}, args={rest_args:#x?})"
        );
        assert_eq!(
            &shared_hle.dram[..],
            &shared_interp.dram[..],
            "{name}: MME2 DRAM diverged (arg0={arg0:#x}, args={rest_args:#x?})"
        );
    }

    #[test]
    fn ampere_hle_macros_match_mme2_interpreter_bit_for_bit() {
        // slot=0x01: AmpereBindUniformBuffer
        const SLOT_01: &[u32] = &[
            0x00000003, 0x1d200000, 0x31c28300, 0x00000003, 0x1d100000, 0x31c18300, 0x00000023,
            0x18c02001, 0xf45c6700, 0x00000003, 0x18c00148, 0x0b900300, 0x00001203, 0x18c00510,
            0x0ba0c300, 0x00000003, 0x18c00120, 0x0810c300, 0x00000003, 0x002f8000, 0x72100300,
            0x00000003, 0x18c00000, 0x061c7f00, 0x00000003, 0x18c00000, 0x040c7f00, 0x0000003f,
            0x18c00400, 0x345c6700, 0x00386383, 0x18c000a3, 0x058c4300, 0x20200003, 0x03c00040,
            0x058c4300, 0x00000003, 0x18c00000, 0xf2400300, 0x00042413, 0x18c00318, 0x0bac4301,
            0x00200007, 0x18c004e0, 0x01ac4300, 0x00000003, 0x18c00000, 0x318c0301, 0x00000003,
            0x18c00000, 0x318c0300,
        ];
        for (stage, dram_map) in [(0u32, 0u32), (4, 0), (8, 3), (10, 0xF), (0xFFFF_FFFF, 0)] {
            assert_ampere_parity(
                "slot_01",
                MacroHleFunctionName::AmpereBindUniformBuffer,
                SLOT_01,
                &[(0x520_u32.wrapping_add(stage), dram_map)],
                stage,
                &[5, 0x1234_5600, 0x0040_00AB],
                |a0, f, sh, st| {
                    ampere_bind_uniform_buffer_core(a0, f, sh, st);
                },
            );
        }

        // slot=0x51: AmpereDrawMeshTasksIndirect
        const SLOT_51: &[u32] = &[
            0x4d144d77, 0x18c00161, 0xb1c00301, 0x8a200003, 0x18c00161, 0x700c0300,
        ];
        for (count, first) in [(1u32, 0u32), (0, 0), (37, 5), (u32::MAX, 0x8000_0000)] {
            assert_ampere_parity(
                "slot_51",
                MacroHleFunctionName::AmpereDrawMeshTasksIndirect,
                SLOT_51,
                &[],
                count,
                &[first],
                |a0, f, _sh, st| {
                    ampere_draw_mesh_tasks_core(a0, f, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x0e: AmpereUpdateUniformBufferState
        const SLOT_0E: &[u32] = &[
            0x0000150f, 0x1907814f, 0x39908300, 0x00000003, 0x18c00000, 0x3010fb00, 0x10586383,
            0x00c00046, 0x038c4301, 0x00200003, 0x18c008c0, 0x038c4300,
        ];
        assert_ampere_parity(
            "slot_0e",
            MacroHleFunctionName::AmpereUpdateUniformBufferState,
            SLOT_0E,
            &[(0x543, 0x4000), (0x53c + 2, 0xAB12_3456)],
            2,
            &[],
            |a0, _f, sh, st| {
                let sz = sh.dram_read(0x543) as i32;
                let addr = sh.dram_read(0x53c_u32.wrapping_add(a0 as u32));
                st.write(0x2380, sz);
                st.write(0x2384, (addr >> 24) as i32);
                st.write(0x2388, (addr << 8) as i32);
            },
        );

        // slot=0x1b: AmpereUpdateUniformBufferStateCbu
        const SLOT_1B: &[u32] = &[
            0x00186383, 0x18c0014d, 0xf1907b00, 0x20a00460, 0x18c40240, 0x318c0301, 0x20202f03,
            0x98c408c0, 0x018c4300,
        ];
        assert_ampere_parity(
            "slot_1b",
            MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu,
            SLOT_1B,
            &[(0x537, 0xCD98_7654)],
            0x123,
            &[],
            |a0, _f, sh, st| {
                let addr = sh.dram_read(0x537);
                st.write(0x2380, 0x900);
                st.write(0x2384, (addr >> 24) as i32);
                st.write(0x2388, (addr << 8) as i32);
                st.write(0x238c, ((a0 as u32) << 2) as i32);
            },
        );

        // slot=0x04: AmpereBindShaderProgram (hit, masked, and full bind)
        const SLOT_04: &[u32] = &[
            0x00000003, 0x5c110001, 0x31c00300, 0x00000003, 0x1c400140, 0x32228300, 0x00000000,
            0x1a0a4000, 0x70507b00, 0x00000003, 0x18c02400, 0x008c7700, 0x00001407, 0x2220014b,
            0x31907b00, 0x0000140f, 0x22100140, 0xb2218300, 0x00000003, 0x1d300000, 0x31c38300,
            0x00000001, 0x05c7c000, 0x31c28300, 0x00000003, 0x18c00000, 0x0e4c7f00, 0x00000003,
            0x18c00000, 0x0c3c7f00, 0x00000000, 0x20030000, 0x0a2c7f00, 0x00000003, 0x18c02400,
            0x300c7700, 0x00046017, 0x18c0041e, 0x0bac4300, 0x20208c00, 0xf8c40046, 0x0f8c4300,
            0x0c206383, 0x18c0003a, 0x4b8c4300, 0x01400003, 0x18c00000, 0x718c0300, 0x20208c00,
            0xd8c40046, 0x0d8c4300, 0x00042413, 0x18c0031f, 0x0bac4300, 0x00a00003, 0x18c00004,
            0x718c0300, 0x0004200f, 0x18c0041e, 0x0bac4300, 0x00200003, 0x18c00048, 0x0b8c4300,
            0x00042003, 0x18c0041e, 0x0bac4301, 0x00200007, 0x18c0041e, 0x0bac4300, 0x00000003,
            0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for (cached, mask) in [(0x777u32, 0xFFu32), (0x111, 0x00), (0x111, 0xFF)] {
            assert_ampere_parity(
                "slot_04",
                MacroHleFunctionName::AmpereBindShaderProgram,
                SLOT_04,
                &[(0x500 + 8, cached), (0x52c, mask)],
                2,
                &[0x777, 0x12AB_CDEF, 0x34FE_DCBA, 0x5300_821F],
                |a0, f, sh, st| {
                    ampere_bind_shader_program_core(a0, f, sh, st);
                },
            );
        }

        // slot=0x1d: AmpereUnbindShaderProgram
        const SLOT_1D: &[u32] = &[
            0x00000003, 0x1c18014b, 0x31907b00, 0x00000003, 0x18c00020, 0x0780c300, 0x00000003,
            0x18c00001, 0x32111300, 0x00000004, 0x390a4140, 0x32210300, 0x00000003, 0x02c7c000,
            0x02003300, 0x00042003, 0x18c00419, 0x07ac4005, 0x00200003, 0x18c00419, 0x078c4004,
        ];
        for mask in [0u32, 0xFF] {
            assert_ampere_parity(
                "slot_1d",
                MacroHleFunctionName::AmpereUnbindShaderProgram,
                SLOT_1D,
                &[(0x52c, mask), (0x500 + 12, 0x9999)],
                0x53,
                &[],
                |a0, _f, sh, st| {
                    ampere_unbind_shader_program_core(a0, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x6b: AmpereUpdateMaskedStateFlag
        const SLOT_6B: &[u32] = &[
            0x00000003, 0x18c00151, 0x71917b00, 0x00000003, 0x1c18014b, 0x71907b00, 0x00000003,
            0x18c00004, 0x3230ab00, 0x00000000, 0x231b0000, 0x0210b700, 0x00000003, 0x18c00000,
            0x02213300, 0x00000003, 0x18c00000, 0x06213b00, 0x00000003, 0x18c00001, 0x700c7700,
            0x00000094, 0x58040008, 0x0580c300, 0x0000009c, 0x58040009, 0x0580c00e, 0x00000003,
            0x18c00009, 0x8580c004, 0x00000003, 0x18c02000, 0xb18c6300, 0x00000003, 0x18c0000a,
            0x0580c300, 0x00341514, 0x59c7c11f, 0x301c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for flag52d in [0u32, 1] {
            for arg in [0x0001_0001u32, 0x0030_0030, 0x00C0_0080, 0x01FF_01A5] {
                assert_ampere_parity(
                    "slot_6b",
                    MacroHleFunctionName::AmpereUpdateMaskedStateFlag,
                    SLOT_6B,
                    &[(0x545, 0x0051), (0x52d, flag52d)],
                    arg,
                    &[],
                    |a0, _f, sh, st| {
                        ampere_update_masked_state_flag_core(a0, sh, |off, val| st.write(off, val));
                    },
                );
            }
        }

        // slot=0x4b: AmpereSetVertexAttribs (grow, shrink, and zero)
        const SLOT_4B: &[u32] = &[
            0x00000003, 0x1a0f8153, 0x31c10300, 0x00000103, 0x18c00e90, 0x31b00300, 0x00185160,
            0x41088000, 0xb02c5f00, 0x40600003, 0x18c00000, 0x318c0300, 0x00001530, 0x59c7e400,
            0x301c6f00, 0x00000003, 0x18c00000, 0xb01c5f00, 0x20200003, 0x00c00000, 0x300c0300,
            0x00000003, 0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for (prev, cnt, args) in [
            (0u32, 2u32, vec![1u32, 2, 3, 4]),
            (4, 1, vec![0xAA, 0xBB]),
            (2, 0, vec![]),
        ] {
            assert_ampere_parity(
                "slot_4b",
                MacroHleFunctionName::AmpereSetVertexAttribs,
                SLOT_4B,
                &[(0x54c, prev)],
                cnt,
                &args,
                |a0, f, sh, st| {
                    ampere_set_vertex_attribs_core(a0, f, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x4d: AmpereSetVertexBuffers (grow, shrink, zero)
        const SLOT_4D: &[u32] = &[
            0x00191c03, 0x1a0f8153, 0x71c10300, 0x00000003, 0x18c00000, 0xb02c5f00, 0x40600003,
            0x18c00000, 0x318c0300, 0x00000000, 0x5ac7c153, 0x44108b00, 0x00000003, 0x18c02000,
            0xf01c6f00, 0x00000003, 0x18c00000, 0xb01c5f00, 0x50a00003, 0x18c00000, 0x318c0300,
            0x00000003, 0x1a0f8153, 0xb1c10300, 0x00191c0f, 0x1c000000, 0xb02c5f00, 0x40600003,
            0x18c00000, 0x318c0300, 0x00185880, 0x41088000, 0xf02c5f00, 0x20200084, 0x18c40008,
            0x018c4300, 0x00000003, 0x18c000f0, 0x81804300, 0x00001538, 0x59c7e400, 0x301c6f00,
            0x00000003, 0x18c00000, 0xb01c5f00, 0x50a00003, 0x18c00000, 0x318c0300, 0x00000003,
            0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for (pa, pb, ca, args) in [
            (
                3u32,
                3u32,
                1u32,
                vec![0x10u32, 0x20, 2, 0b1011, 0x30, 0x40, 0x50, 0x60],
            ),
            (2, 2, 0, vec![0, 0]),
        ] {
            assert_ampere_parity(
                "slot_4d",
                MacroHleFunctionName::AmpereSetVertexBuffers,
                SLOT_4D,
                &[(0x54d, pa), (0x54e, pb)],
                ca,
                &args,
                |a0, f, sh, st| {
                    ampere_set_vertex_buffers_core(a0, f, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x49: AmpereSetRasterStateFlag
        const SLOT_49: &[u32] = &[
            0x00000003, 0x1c080152, 0xf1907b00, 0x00000003, 0x18c00000, 0x02003b01, 0x0114152f,
            0x18c0011f, 0x43ac7c16,
        ];
        for (old, new) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)] {
            assert_ampere_parity(
                "slot_49",
                MacroHleFunctionName::AmpereSetRasterStateFlag,
                SLOT_49,
                &[(0x54b, old)],
                new,
                &[],
                |a0, _f, sh, st| {
                    ampere_set_raster_state_flag_core(a0, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x2e: AmpereSetRtControl
        const SLOT_2E: &[u32] = &[
            0x00000003, 0x1c20014e, 0xb190fb00, 0x000004a3, 0x98140000, 0x31c18300, 0x000014e0,
            0x99c7c040, 0x0781c300, 0x000000a0, 0x3804014e, 0x459c7f00, 0x00000003, 0x18c02001,
            0x300c7700, 0x00000003, 0x18c02000, 0x841c6f00, 0x00018400, 0x44242000, 0xb18c6300,
            0x00000003, 0x18c01840, 0x02424300, 0x20340003, 0x03c00436, 0x304c0301, 0x00000003,
            0x18c00000, 0x318c0300,
        ];
        for d53a in [0x000u32, 0x104, 0x1FF] {
            assert_ampere_parity(
                "slot_2e",
                MacroHleFunctionName::AmpereSetRtControl,
                SLOT_2E,
                &[(0x53a, d53a)],
                0x0800_1234,
                &[0x0001_05AB],
                |a0, f, sh, st| {
                    ampere_set_rt_control_core(a0, f, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x67: AmpereSetRenderEnableFlag
        const SLOT_67: &[u32] = &[
            0x00000003, 0x1a1f8153, 0xf1c10300, 0x00000007, 0x19000008, 0x0580c300, 0x00010800,
            0x431c0004, 0x32312700, 0x00140003, 0x18c00153, 0x70008049, 0x00200000, 0x7ac7c153,
            0xf01c0300,
        ];
        for (old, arg) in [(0u32, 0u32), (0, 1), (0x0001, 0), (0x1234_0000, 0)] {
            assert_ampere_parity(
                "slot_67",
                MacroHleFunctionName::AmpereSetRenderEnableFlag,
                SLOT_67,
                &[(0x54f, old)],
                arg,
                &[],
                |a0, _f, sh, st| {
                    ampere_set_render_enable_flag_core(a0, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x68: AmpereSetScissorEnableAndBounds
        const SLOT_68: &[u32] = &[
            0x00000003, 0x1a278153, 0xf1c00300, 0x00000210, 0x180c0008, 0x01804300, 0x00000000,
            0x201a4000, 0x43912700, 0x00082200, 0x3ac406a0, 0x04213700, 0x00400003, 0x00c00000,
            0x04423300, 0x40600003, 0x18c00000, 0x06423b00, 0x000000c0, 0x98040004, 0x3240a700,
            0x00181537, 0x18c00000, 0x71900029, 0x00200000, 0x9ac7c153, 0xf00c0300,
        ];
        for (old, a0, a1, a2) in [
            (0u32, 0x00u32, 0x1111_2222u32, 0x3333_4444u32),
            (0, 0x01, 0x0000_0780, 0x0000_0438),
            (0x0001_0000, 0x50, 0xAAAA_BBBB, 0xCCCC_DDDD),
            (0x0000_0004, 0x20, 0x0000_0000, 0xFFFF_FFFF),
            (0x0001_0004, 0x20, 0x1234_5678, 0x8765_4321),
            (0xFFFF_FFFF, 0xF0, 0xDEAD_BEEF, 0xCAFE_BABE),
            (0x0000_0000, 0xF1, 0x0102_0304, 0x0506_0708),
        ] {
            assert_ampere_parity(
                "slot_68",
                MacroHleFunctionName::AmpereSetScissorEnableAndBounds,
                SLOT_68,
                &[(0x54f, old)],
                a0,
                &[a1, a2],
                |arg0, f, sh, st| {
                    let arg1 = fetch_param(f).word;
                    let arg2 = fetch_param(f).word;
                    ampere_set_scissor_enable_and_bounds_core(arg0, arg1, arg2, sh, |off, val| {
                        st.write(off, val);
                    });
                    assert!(f.is_empty(), "all arguments are consumed");
                },
            );
        }

        // slot=0x14: AmpereSetClipDistances
        const SLOT_14: &[u32] = &[
            0x00000003, 0x1c00014b, 0x71947b00, 0x00000080, 0x184c014b, 0x819c7f00, 0x00000007,
            0x18c00003, 0xb49c7700, 0x00000003, 0x9ac7c14b, 0xf1c38300, 0x00000003, 0x9ac7c14c,
            0x31c30300, 0x00000003, 0x9ac7c14c, 0x71c28300, 0x00000003, 0x9ac7c14c, 0xb1c20300,
            0x00000003, 0x9ac7c14c, 0xf1c18300, 0x00000003, 0x9ac7c14d, 0x31c10300, 0x00000003,
            0x9ac7c14d, 0x71c08300, 0x00000003, 0x9ac7c14d, 0xb1c00300, 0x00000003, 0x18c00001,
            0x708c7700, 0x20340003, 0x06c00524, 0x307c0300, 0x20200003, 0x04c00000, 0x305c0300,
            0x20200003, 0x02c00000, 0x303c0300, 0x20200003, 0x00c00000, 0x301c0300, 0x00340003,
            0x18c00020, 0xb09c0103, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for (d52d, arg0) in [(0u32, 0u32), (0, 1), (1, 1), (1, 0)] {
            assert_ampere_parity(
                "slot_14",
                MacroHleFunctionName::AmpereSetClipDistances,
                SLOT_14,
                &[(0x52d, d52d)],
                arg0,
                &[11, 22, 33, 44, 55, 66, 77, 88],
                |a0, f, sh, st| {
                    ampere_set_clip_distances_core(a0, f, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x34, 0x35, 0x53: DRAM write HLEs
        const SLOT_34: &[u32] = &[
            0x00000003, 0x18c00000, 0x3bcc7f01, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        assert_ampere_parity(
            "slot_34",
            MacroHleFunctionName::AmpereWriteDram1,
            SLOT_34,
            &[],
            0x123,
            &[0xDEAD_BEEF],
            |a0, f, sh, _| {
                assert!(try_execute_dram_only(
                    MacroHleFunctionName::AmpereWriteDram1,
                    a0,
                    f,
                    sh
                ));
            },
        );
        const SLOT_35: &[u32] = &[
            0x00000007, 0x3c080000, 0x33c00301, 0x00000003, 0xa1c7c000, 0x380c7f00,
        ];
        assert_ampere_parity(
            "slot_35",
            MacroHleFunctionName::AmpereWriteDram2,
            SLOT_35,
            &[],
            0x200,
            &[0x1111_2222, 0x3333_4444],
            |a0, f, sh, _| {
                assert!(try_execute_dram_only(
                    MacroHleFunctionName::AmpereWriteDram2,
                    a0,
                    f,
                    sh
                ));
            },
        );
        const SLOT_53: &[u32] = &[
            0x00000843, 0x98140080, 0x39804300, 0x00000007, 0x20080078, 0x4581c300, 0x00000080,
            0x58240000, 0xf03c5f00, 0x00000003, 0x40000000, 0xb80c7f00, 0x00000003, 0x41080000,
            0xb81c7f00, 0x00000003, 0x18c02400, 0x304c7701, 0x00000003, 0x18c00000, 0x380c7f00,
        ];
        for count in [0u32, 1, 2, 5] {
            let vals: Vec<u32> = (0..count).map(|i| 0xA000 + i).collect();
            assert_ampere_parity(
                "slot_53",
                MacroHleFunctionName::AmpereWriteDramBulk,
                SLOT_53,
                &[],
                (count << 16) | 0x310,
                &vals,
                |a0, f, sh, _| {
                    assert!(try_execute_dram_only(
                        MacroHleFunctionName::AmpereWriteDramBulk,
                        a0,
                        f,
                        sh
                    ));
                },
            );
        }

        // slot=0x08: AmpereUpdateTscCache
        const SLOT_08: &[u32] = &[
            0x00001527, 0x190f8152, 0x3192fb00, 0x00000003, 0x1c200152, 0xb1907b00, 0x00000003,
            0x1d100000, 0x31c18300, 0x00000000, 0x610bc000, 0x0852bf00, 0x00000000, 0x250b8000,
            0x04003f00, 0x00000003, 0x1a000006, 0x4010bb00, 0x00341520, 0x99c7c12c, 0xb00c0025,
            0x00001528, 0x59c7c152, 0x479c7c24,
        ];
        for changed in [false, true] {
            assert_ampere_parity(
                "slot_08",
                MacroHleFunctionName::AmpereUpdateTscCache,
                SLOT_08,
                &[(0x548, 1), (0x549, 2), (0x54a, 3)],
                1,
                &[2, if changed { 99 } else { 3 }],
                |a0, f, sh, st| {
                    ampere_update_tsc_cache_core(a0, f, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x15: AmpereSetRenderEnableCondition
        const SLOT_15: &[u32] = &[
            0x00740003, 0x18c00155, 0xb18c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        assert_ampere_parity(
            "slot_15",
            MacroHleFunctionName::AmpereSetRenderEnableCondition,
            SLOT_15,
            &[],
            3,
            &[],
            |a0, _f, _sh, st| st.write(RENDER_ENABLE_CONDITION_OFFSET, a0),
        );

        // slot=0x17: AmpereSetBlendSwizzle
        const SLOT_17: &[u32] = &[
            0x0d145387, 0x18c00538, 0x31c00300, 0x20200230, 0x18c40021, 0x018c4300, 0x20200200,
            0x18c40022, 0x018c4300, 0x00540250, 0x18c40559, 0xb18c0300, 0x20200260, 0x18c40027,
            0x018c4301, 0x00200003, 0x18c00024, 0x018c4300,
        ];
        assert_ampere_parity(
            "slot_17",
            MacroHleFunctionName::AmpereSetBlendSwizzle,
            SLOT_17,
            &[],
            0x1234_5678,
            &[],
            |a0, _f, _sh, st| ampere_set_blend_swizzle_core(a0, |off, val| st.write(off, val)),
        );

        // slot=0x1a: AmpereSetClearBlitState
        const SLOT_1A: &[u32] = &[
            0x40740003, 0x18c004ff, 0x718c0300, 0x0c74121f, 0x18c0015d, 0x318c0300, 0x0141a207,
            0x18c003eb, 0x318c0300, 0x9d145947, 0x18c000e0, 0x318c0301, 0x00d44447, 0x18c001a0,
            0x318c0300,
        ];
        assert_ampere_parity(
            "slot_1a",
            MacroHleFunctionName::AmpereSetClearBlitState,
            SLOT_1A,
            &[],
            0xAAAA_0001,
            &[0xBBBB_0002, 0xCCCC_0003],
            |a0, f, _sh, st| ampere_set_clear_blit_state_core(a0, f, |off, val| st.write(off, val)),
        );

        // slot=0x06: AmpereClearSurfaceLayered (hash & layer-loop verification)
        const SLOT_06: &[u32] = &[
            0x00740003, 0x1d00019d, 0x31c08300, 0x00000007, 0x18c02400, 0x340c7700, 0x00000003,
            0x18c00000, 0x72000b00, 0x00000003, 0x18c00000, 0xb00c5f00, 0x00200003, 0x18c00100,
            0x32108300, 0x00000003, 0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for layers in [1u32, 2, 6] {
            assert_ampere_parity(
                "slot_06",
                MacroHleFunctionName::AmpereClearSurfaceLayered,
                SLOT_06,
                &[],
                0x3F,
                &[layers],
                |a0, f, _sh, st| {
                    let raw_count = fetch_param(f).word as u32;
                    let cnt = if raw_count == 1 {
                        1
                    } else {
                        1 + ((raw_count.wrapping_sub(1)) & 0xFFFF)
                    };
                    for i in 0..cnt {
                        st.write(0x19D0, (a0 as u32).wrapping_add(i * 0x400) as i32);
                    }
                },
            );
        }

        // slot=0x3d: AmpereComputeUploadInlineUbo (0, 1, and 3 pairs)
        const SLOT_3D: &[u32] = &[
            0x0000068f, 0x980c0000, 0x31c10300, 0x00184183, 0x18c00000, 0xb2100300, 0x60200007,
            0x18c003e8, 0x018c4300, 0x40600003, 0x18c00000, 0x318c0300, 0x00d40107, 0x18c0001b,
            0x318c0300, 0x00540840, 0x58c4001b, 0x718c0300, 0x20200087, 0x19c78008, 0x319c7b00,
            0x0040008b, 0x19c78000, 0xb01c5f00, 0x40600003, 0x18c00000, 0x318c0300, 0x00000003,
            0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for pairs in [0u32, 1, 3] {
            let mut rest = vec![0x0001_u32, 0x2000_4000_u32];
            for i in 0..(pairs * 2) {
                rest.push(0x9000 + i);
            }
            let arg0 = (0xBEEF_u32 << 16) | (pairs << 3);
            assert_ampere_parity(
                "slot_3d",
                MacroHleFunctionName::AmpereComputeUploadInlineUbo,
                SLOT_3D,
                &[(0x20, 11), (0x21, 22), (0x22, 33)],
                arg0,
                &rest,
                |a0, f, sh, st| {
                    let mut words = Vec::new();
                    let dst = ampere_compute_upload_inline_ubo_core(
                        a0,
                        f,
                        sh,
                        |off, val| st.write(off, val),
                        &mut words,
                    );
                    assert_eq!(dst, 0x0001_2000_4000);
                    for w in words {
                        st.write(0x01B4, w);
                    }
                },
            );
        }

        // slot=0x3b: AmpereDispatchInlineQmd (with and without the dispatch enabled)
        const SLOT_3B: &[u32] = &[
            0x00000003, 0x18c0000b, 0x3191fb00, 0x00000087, 0x190f8008, 0x31917b00, 0x0078431f,
            0x18c00008, 0xb1907b00, 0x40600003, 0x18c00000, 0x31810066, 0x40600003, 0x18c00000,
            0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300,
            0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x20200003,
            0x01c00000, 0x302c0300, 0x30200003, 0x18c00000, 0x300c0300, 0x40600003, 0x18c00000,
            0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300,
            0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003,
            0x18c00000, 0x318c0300, 0x20200093, 0x19c78008, 0xf19c7b00, 0x2020009b, 0x19c78009,
            0x719c7b00, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300,
            0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003,
            0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000,
            0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300,
            0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003,
            0x18c00000, 0x318c0300, 0x50600003, 0x18c00000, 0x318c0300, 0x50a00003, 0x18c00000,
            0x318c0300, 0x50a00003, 0x18c00000, 0x318c0301, 0x40600003, 0x18c00000, 0x318c0300,
        ];
        let dispatch_args: Vec<u32> = (0..52).map(|i| 0xA000_0000 + i).collect();
        for enable in [0u32, 1, u32::MAX] {
            // Missing arguments read as zero.
            for args in [&dispatch_args[..], &dispatch_args[..20]] {
                assert_ampere_parity(
                    "slot_3b",
                    MacroHleFunctionName::AmpereDispatchInlineQmd,
                    SLOT_3B,
                    &[
                        (0x20, 11),
                        (0x21, 22),
                        (0x22, 33),
                        (0x23, 44),
                        (0x24, 55),
                        (0x25, 66),
                        (0x26, 77),
                        (0x2C, enable),
                    ],
                    0x1234_5678,
                    args,
                    |a0, f, sh, st| {
                        let registers = ampere_dispatch_inline_qmd_core(a0, f, sh);
                        for (offset, value) in
                            (INLINE_QMD_REGISTERS_START..).step_by(4).zip(registers)
                        {
                            st.write(offset, value);
                        }
                        assert!(f.is_empty(), "all arguments are consumed");
                    },
                );
            }
        }

        // slot=0x44: AmpereComputePatchAndScheduleQmd
        const SLOT_44: &[u32] = &[
            0x00000003, 0x1d100000, 0x31c30300, 0x00000003, 0x1a2f8009, 0xf1c00300, 0x00000003,
            0x18c00040, 0x0180c300, 0x00000420, 0x1824143e, 0x0010c300, 0x00000000, 0xa4200044,
            0x0181c300, 0x00d40013, 0x18c00418, 0x0a318300, 0x20a00460, 0x98c40000, 0x718c0300,
            0x002001a3, 0x18c008c0, 0x09ac4300, 0x10d44107, 0x18c0041b, 0x306c0300, 0x00d40033,
            0x18c00418, 0x318c0300, 0x20a00460, 0x98c40000, 0x718c0300, 0x00200343, 0x18c008c0,
            0x09ac4300, 0x00d44107, 0x18c0001b, 0x318c0300, 0x2035e0fc, 0x01c4001b, 0x702c0300,
            0x1a600003, 0x18c0002b, 0x703c0300, 0x1d1402b7, 0x18c00c2c, 0x304c0301, 0x01140e43,
            0x18c01c2c, 0x07ac7f00,
        ];
        for (base, a0, a1, a2, a3) in [
            (
                0x0012_3400_u32,
                0xDEAD_BEEF_u32,
                0x1122_3344_u32,
                0x0003_0201_u32,
                0x5566_7788_u32,
            ),
            (
                0x00FF_FFF0_u32,
                0x0000_0001_u32,
                0xCAFE_BABE_u32,
                0x8020_18AB_u32,
                0xFFFF_FFFF_u32,
            ),
            (
                0xFFFF_FFF8_u32,
                0x8000_0000_u32,
                0x0000_0000_u32,
                0xFFFF_FFFF_u32,
                0x0123_4567_u32,
            ),
            (
                0x0000_0000_u32,
                0x1357_2468_u32,
                0x2468_1357_u32,
                0x7F00_FF55_u32,
                0x9ABC_DEF0_u32,
            ),
        ] {
            assert_ampere_parity(
                "slot_44",
                MacroHleFunctionName::AmpereComputePatchAndScheduleQmd,
                SLOT_44,
                &[(0x27, base)],
                a0,
                &[a1, a2, a3],
                |arg0, f, sh, st| {
                    ampere_compute_patch_and_schedule_qmd_core(arg0, f, sh, |off, val| {
                        st.write(off, val);
                    });
                    assert!(f.is_empty(), "all arguments are consumed");
                },
            );
        }

        // slot=0x25 & slot=0x26 hash verification
        const SLOT_25: &[u32] = &[
            0x4c744d77, 0x18c00161, 0xb18c0301, 0x8a600003, 0x18c00161, 0x718c0300,
        ];
        const SLOT_26: &[u32] = &[
            0x00000003, 0x1d100000, 0x31c18300, 0x00940003, 0x18c000d7, 0x71c08300, 0x0c74638f,
            0x18c00143, 0xb1c00300, 0x20c01913, 0x00c00001, 0x301c5f00, 0x2c340d7b, 0x02c00161,
            0xb03c0300, 0x01140003, 0x18c00161, 0x718c0300, 0x00000007, 0x18c01a10, 0x3431c300,
            0x0d14638f, 0x18c00143, 0xb18c0301, 0x60a00003, 0x18c00191, 0x318c0300,
        ];
        let caps = Capabilities::default();
        assert_eq!(
            try_get_ampere_macro_hle_function(&words_to_i32(SLOT_25), &caps),
            Some(MacroHleFunctionName::AmpereDrawArrays)
        );
        assert_eq!(
            try_get_ampere_macro_hle_function(&words_to_i32(SLOT_26), &caps),
            Some(MacroHleFunctionName::AmpereDrawArraysIndirect)
        );
        // They would be recognized without the hash as well.
        assert_eq!(
            probe_mme2(&words_to_i32(SLOT_25)),
            Some(MacroHleFunctionName::AmpereDrawArrays)
        );
        assert_eq!(
            probe_mme2(&words_to_i32(SLOT_26)),
            Some(MacroHleFunctionName::AmpereDrawArraysIndirect)
        );

        // slot=0x2c (AmpereMultiDrawElementsIndirectCount, 28 insts = 336 bytes)
        const SLOT_2C: &[u32] = &[
            0x0000_0003,
            0x1d00_0000,
            0x31c2_8300,
            0x0000_0003,
            0x1d20_0000,
            0x31c4_0300,
            0x0000_0003,
            0x1c30_2000,
            0x81cc_6f00,
            0x0000_0003,
            0x18c0_0000,
            0x3003_0300,
            0x0000_0003,
            0x18c0_0005,
            0x0c5c_6700,
            0x0000_0007,
            0x18c0_1a10,
            0x3483_c300,
            0x0000_0003,
            0x18c0_2004,
            0x8c5c_7700,
            0x0014_0003,
            0x1d10_017d,
            0xf1c1_8300,
            0x4a60_0003,
            0x18c0_0111,
            0xb1d0_8300,
            0x3034_0003,
            0x1c00_0543,
            0x701c_0300,
            0x10d4_1903,
            0x18c0_0638,
            0xf01c_0300,
            0x2020_0003,
            0x05c0_0000,
            0x300c_0300,
            0x0000_0003,
            0x18c0_2001,
            0xf02c_7700,
            0x2c34_17e3,
            0x03c0_0161,
            0xb08c_0300,
            0x0114_0007,
            0x18c0_0161,
            0x7421_0b00,
            0x0000_0003,
            0x18c0_2001,
            0x302c_7700,
            0x2c34_17e3,
            0x03c0_0161,
            0xb07c_0300,
            0x0114_0007,
            0x18c0_0161,
            0x7421_0b00,
            0x0000_0003,
            0x18c0_07ff,
            0xb02c_7700,
            0x0000_0007,
            0x2528_2001,
            0x304c_7700,
            0x0000_0003,
            0x18c0_2000,
            0xcc5c_7700,
            0x0000_0003,
            0x18c0_0000,
            0xb04c_5f00,
            0x0000_0003,
            0x18c0_0000,
            0x31cc_0300,
            0x0000_0003,
            0x18c0_07fc,
            0x0c5c_7700,
            0x9d14_1437,
            0x18c0_0111,
            0xb18c_0300,
            0x0d14_638f,
            0x18c0_0143,
            0xb18c_0300,
            0x60a0_0003,
            0x18c0_0190,
            0x318c_0301,
            0x50a0_0003,
            0x18c0_0000,
            0x318c_0300,
        ];
        let caps_no_ind = Capabilities {
            supports_indirect_parameters: false,
            ..Capabilities::default()
        };
        assert_eq!(
            try_get_ampere_macro_hle_function(&words_to_i32(SLOT_2C), &caps_no_ind),
            None
        );
        let caps_ind = Capabilities {
            supports_indirect_parameters: true,
            ..Capabilities::default()
        };
        assert_eq!(
            try_get_ampere_macro_hle_function(&words_to_i32(SLOT_2C), &caps_ind),
            Some(MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount)
        );

        // Verify interpreted `SLOT_2C` matches `multi_draw_indirect_count_args(true, ...)`
        // argument layout: (start_draw, end_draw, topology, padding_words, draw_count,
        // [index_count, instance_count, first_index, base_vertex, base_instance, pad...]*);
        // note `SLOT_2C` skips trailing padding after the final draw.
        let slot_2c_code = words_to_i32(SLOT_2C);
        let mut shared_2c = Mme2SharedState::new();
        let mut st_2c = RecState::default();
        let mut fifo_2c = make_fifo(&[
            2,    // end_draw
            4,    // topology (Triangles)
            1,    // padding_words
            2,    // draw_count
            6,    // draw 0: index_count
            1,    // draw 0: instance_count
            0,    // draw 0: first_index
            10,   // draw 0: base_vertex
            20,   // draw 0: base_instance
            0xAA, // draw 0: inter-draw padding word
            3,    // draw 1: index_count
            2,    // draw 1: instance_count
            6,    // draw 1: first_index
            30,   // draw 1: base_vertex
            40,   // draw 1: base_instance
        ]);
        execute_mme2(
            &slot_2c_code,
            0,
            0, // start_draw
            &mut fifo_2c,
            &mut shared_2c,
            &mut st_2c,
            None,
            None,
        );
        assert!(fifo_2c.is_empty(), "all slot=0x2c arguments consumed");
        assert_eq!(
            st_2c.writes,
            [
                // Draw 0: first_index=0, base_vertex=10, base_instance=20, draw_id=0, 1 instance
                (0x17DC, 0),
                (0x1118, 10),
                (0x1434, 10),
                (0x1438, 20),
                (0x238C, 0x640),
                (0x2390, 10),
                (0x2394, 20),
                (0x2398, 0),
                (0x1618, 4),
                (0x17E0, 6),
                (0x1614, 0),
                // Draw 1: first_index=6, base_vertex=30, base_instance=40, draw_id=1, 2 instances
                (0x17DC, 6),
                (0x1118, 30),
                (0x1434, 30),
                (0x1438, 40),
                (0x238C, 0x640),
                (0x2390, 30),
                (0x2394, 40),
                (0x2398, 1),
                (0x1618, 4),
                (0x17E0, 3),
                (0x1614, 0),
                (0x1618, 4 | (1 << 26)),
                (0x17E0, 3),
                (0x1614, 0),
                // Epilogue resets base vertex / base instance / draw parameters UBO to 0
                (0x1118, 0),
                (0x1434, 0),
                (0x1438, 0),
                (0x238C, 0x640),
                (0x2390, 0),
                (0x2394, 0),
                (0x2398, 0),
            ]
        );
    }
}

#[cfg(test)]
mod mesh_draw_tests {
    use std::sync::Arc;

    use core::mem::offset_of;

    use ryujinx_common::configuration::DirtyHacks;

    use super::*;
    use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
    use crate::engine::guest_write_journal::GuestWriteJournal;
    use crate::engine::test_utils::MockRenderer;
    use crate::engine::threed::draw_manager::mesh_probe::{self, MeshCall};
    use crate::engine::threed::state_structs::ShaderState;
    use crate::engine::threed::threed_class_state::ThreedClassState;
    use crate::gpu_channel::GpuChannel;
    use crate::gpu_context::GpuContext;
    use crate::graphics_config::GraphicsConfig;
    use crate::image::sampler_pool_cache::SamplerPoolCache;
    use crate::image::texture_cache::TextureCache;
    use crate::image::texture_manager::TextureManager;
    use crate::image::texture_pool_cache::TexturePoolCache;
    use crate::memory::buffer::tests_support::make_test_deps;
    use crate::memory::support_buffer_updater::SupportBufferUpdater;
    use crate::memory::{BufferCache, BufferManager, MemoryManager, PhysicalMemory, PteKind};
    use crate::null_renderer::recording::{self, PipelineCall};
    use crate::shader::ShaderCache;

    /// Where the parameters of the draws are: 4 pages that follow each other in physical
    /// memory too, and then one that does not.
    const PARAMS_VA: u64 = 0x10_0000;
    const PARAMS_PA: u64 = 0x2_0000;
    const PARAMS_PAGES: u64 = 4;
    /// The draw count of multi draws, on a page of its own.
    const COUNT_VA: u64 = 0x20_0000;
    const COUNT_PA: u64 = 0x4_0000;
    const SHADER_VA: u64 = 0x30_0000;
    const SHADER_PA: u64 = 0x5_0000;

    const FIRST_REGISTER: i32 = 0x0D74;
    const COUNT_REGISTER: i32 = 0x0D78;

    /// The 3D engine, with a mesh shader set and all that draws need.
    struct Fx {
        ctx: Arc<GpuContext<MockRenderer>>,
        phys: Arc<PhysicalMemory>,
        mm: Arc<MemoryManager>,
        bm: BufferManager,
        bc: BufferCache,
        tm: TextureManager<MockRenderer>,
        tc: TextureCache<MockRenderer>,
        tpc: TexturePoolCache<MockRenderer>,
        spc: SamplerPoolCache<MockRenderer>,
        sc: ShaderCache<MockRenderer>,
        sbu: SupportBufferUpdater,
        guest_writes: GuestWriteJournal,
        threed: ThreeDClass<MockRenderer>,
    }

    /// Builds the [`StateUpdaterDeps`] of a fixture next to its engine.
    macro_rules! deps {
        ($fx:ident) => {
            StateUpdaterDeps {
                context: &$fx.ctx,
                memory_manager: &$fx.mm,
                physical_memory: &$fx.phys,
                buffer_manager: &mut $fx.bm,
                buffer_cache: &mut $fx.bc,
                texture_manager: &mut $fx.tm,
                texture_cache: &mut $fx.tc,
                texture_pool_cache: &mut $fx.tpc,
                sampler_pool_cache: &mut $fx.spc,
                shader_cache: &mut $fx.sc,
                support_buffer_updater: &mut $fx.sbu,
                guest_writes: &$fx.guest_writes,
            }
        };
    }

    impl Fx {
        fn new() -> Self {
            let ctx = Arc::new(GpuContext::new(
                MockRenderer,
                GraphicsConfig::default(),
                DirtyHacks::default(),
            ));
            ctx.set_gpu_thread();
            let (buffer_renderer, phys, buffer_ctx) = make_test_deps(0x10_0000);
            let bc = BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx);
            let mm = Arc::new(MemoryManager::new(Box::new(Arc::clone(&phys))));
            let channel = Arc::new(GpuChannel::new(Arc::new(GPFifoDevice::new())));
            channel.bind_memory(Arc::clone(&mm));

            let params_size = PARAMS_PAGES * PAGE_SIZE;
            mm.map(PARAMS_PA, PARAMS_VA, params_size, PteKind::Pitch);
            mm.map(
                PARAMS_PA + 2 * params_size,
                PARAMS_VA + params_size,
                PAGE_SIZE,
                PteKind::Pitch,
            );
            mm.map(COUNT_PA, COUNT_VA, PAGE_SIZE, PteKind::Pitch);
            mm.map(SHADER_PA, SHADER_VA, PAGE_SIZE, PteKind::Pitch);
            phys.write_untracked(SHADER_PA, &mesh_shader());

            let mut fx = Self {
                threed: ThreeDClass::new(Arc::clone(&ctx), channel),
                tm: TextureManager::new(),
                tc: TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys)),
                tpc: TexturePoolCache::new(Arc::clone(&ctx)),
                spc: SamplerPoolCache::new(Arc::clone(&ctx)),
                sc: ShaderCache::new(Arc::clone(&ctx), Arc::new(MockRenderer)),
                sbu: SupportBufferUpdater::new(),
                bm: BufferManager::new(),
                guest_writes: GuestWriteJournal::default(),
                ctx,
                phys,
                mm,
                bc,
            };
            fx.threed.set_ampere_mode(true);
            let vertex_shader = offset_of!(ThreedClassState, shader_state)
                + size_of::<ShaderState>()
                + offset_of!(ShaderState, program_address);
            for (offset, value) in [
                (vertex_shader, (SHADER_VA >> 32) as i32),
                (vertex_shader + 4, SHADER_VA as i32),
                (offset_of!(ThreedClassState, mesh_control), 1),
                // Triangles, and at most 64 vertices and 126 primitives.
                (
                    offset_of!(ThreedClassState, mesh_shader_a),
                    2 | (64 << 4) | (126 << 13),
                ),
                (offset_of!(ThreedClassState, mesh_shader_b), 32 << 20),
                (offset_of!(ThreedClassState, rasterize_enable), 1),
            ] {
                fx.write(offset, value);
            }
            let _ = (recording::take(), mesh_probe::take());
            fx
        }

        fn write(&mut self, offset: usize, value: i32) {
            self.threed
                .write(offset as i32, value, None, &mut deps!(self));
        }

        fn disable_mesh_shader(&mut self) {
            self.write(offset_of!(ThreedClassState, mesh_control), 0);
        }

        /// Puts `words` into guest memory, as if the GPU had written them.
        fn write_by_gpu(&mut self, gpu_va: u64, words: &[i32]) {
            let addresses = (gpu_va..)
                .step_by(4)
                .zip(words)
                .map(|(va, _)| self.mm.translate(va));
            let addresses: Vec<u64> = addresses.collect();
            // The buffers take what is there when they are created.
            for (&address, word) in addresses.iter().zip(words) {
                self.phys.write_untracked(address, &word.to_le_bytes());
                self.bc.force_dirty_range(address, 4);
            }
            for address in addresses {
                self.bc.create_buffer(address, 4, BufferStage::Compute);
                self.bc.get_buffer(address, 4, BufferStage::Compute, true);
            }
        }

        fn is_modified(&mut self, gpu_va: u64, size: u64) -> bool {
            let deps = deps!(self);
            is_modified_cached(&mut self.threed, gpu_va, size, &deps)
        }

        /// Runs a macro, and returns what mesh draws that takes.
        fn run(
            &mut self,
            name: MacroHleFunctionName,
            first_argument: FifoWord,
            mut args: VecDeque<FifoWord>,
        ) -> Vec<MeshCall> {
            let _ = mesh_probe::take();
            execute_with_mme2(
                name,
                first_argument,
                &mut args,
                &mut self.threed,
                &mut deps!(self),
                &mut Mme2SharedState::new(),
            );
            mesh_probe::take()
        }

        /// Draws the task count and first task that were fetched as `words` from
        /// `addresses`.
        fn draw_from(&mut self, addresses: [u64; 2], words: [i32; 2]) -> Vec<MeshCall> {
            let [count, first] = [0, 1].map(|n| FifoWord::new(addresses[n], words[n]));
            let name = MacroHleFunctionName::AmpereDrawMeshTasksIndirect;
            self.run(name, count, VecDeque::from([first]))
        }

        fn draw(&mut self, gpu_va: u64, words: [i32; 2]) -> Vec<MeshCall> {
            self.draw_from([gpu_va, gpu_va + 4], words)
        }

        fn multi_draw(&mut self, draws: &MultiDraw) -> Vec<MeshCall> {
            let direct = |word| FifoWord::new(u64::MAX, word);
            let mut args = VecDeque::from([
                direct(draws.max_draw_count),
                direct(draws.padding_words),
                FifoWord::new(COUNT_VA, draws.draw_count),
            ]);
            let words = draws.words();
            args.extend((PARAMS_VA..).step_by(4).zip(words).map(|(mut va, word)| {
                if va - PARAMS_VA >= draws.split_at {
                    va += 0x100;
                }
                FifoWord::new(va, word)
            }));
            let name = MacroHleFunctionName::AmpereMultiDrawMeshTasksIndirectCount;
            self.run(name, direct(draws.start_draw), args)
        }
    }

    /// Arguments of the macro for multi draws.
    #[derive(Clone)]
    struct MultiDraw {
        start_draw: i32,
        max_draw_count: i32,
        padding_words: i32,
        /// What was fetched for the draw count.
        draw_count: i32,
        /// First task and task count of each entry, as they were fetched.
        entries: Vec<(i32, i32)>,
        /// Bytes of entries that are together in memory.
        split_at: u64,
    }

    impl MultiDraw {
        fn new(draw_count: i32, entries: &[(i32, i32)]) -> Self {
            Self {
                start_draw: 0,
                max_draw_count: entries.len() as i32,
                padding_words: 0,
                draw_count,
                entries: entries.to_vec(),
                split_at: u64::MAX,
            }
        }

        /// Returns the entries with the words between them.
        fn words(&self) -> Vec<i32> {
            let entries = self.entries.iter();
            entries
                .flat_map(|&(first, count)| {
                    let mut words = vec![count, first];
                    words.resize(2 + self.padding_words as usize, -1);
                    words
                })
                .collect()
        }
    }

    /// A mesh shader with a position as its only output, which emits nothing.
    fn mesh_shader() -> Vec<u8> {
        // Header of a tessellation evaluation shader (what mesh shaders use), version 4.
        let mut header = [0u32; 32];
        header[0] = 1 | (4 << 5) | (3 << 10);
        header[13] = 0xF << 12;
        // Always runs, without a condition.
        let exit = [0x94D | (7 << 12), 7u64 << 23];
        let header = header.into_iter().flat_map(u32::to_le_bytes);
        header
            .chain(exit.into_iter().flat_map(u64::to_le_bytes))
            .collect()
    }

    /// Returns the size of the commands, the size of the count, the most draws, the stride
    /// and whether the GPU ran them, of the only draw in `calls`. It has to be an indirect
    /// one with a single state update.
    #[track_caller]
    fn indirect_draw(calls: &[MeshCall]) -> (i32, Option<i32>, i32, i32, bool) {
        let [
            MeshCall::UpdateState,
            MeshCall::DrawIndirect {
                commands,
                count,
                max_draw_count,
                stride,
                on_gpu,
            },
        ] = calls
        else {
            panic!("expected one indirect draw: {calls:?}");
        };
        let count = count.map(|count| count.size);
        (commands.size, count, *max_draw_count, *stride, *on_gpu)
    }

    /// Mesh draws that share one state update.
    fn one_batch(draws: &[(i32, i32)]) -> Vec<MeshCall> {
        vec![MeshCall::UpdateState, MeshCall::Draw(draws.to_vec())]
    }

    #[test]
    fn mesh_draws_take_what_was_fetched_unless_the_gpu_wrote_it() {
        let mut fx = Fx::new();
        assert!(fx.threed.is_mesh_shader_enabled());
        assert_eq!(fx.draw(PARAMS_VA, [3, 2]), one_batch(&[(2, 3)]));
        // So do those with their parameters in the command buffer.
        assert_eq!(fx.draw_from([u64::MAX; 2], [5, 4]), one_batch(&[(4, 5)]));
        assert_eq!(fx.threed.read(FIRST_REGISTER), 4);
        assert_eq!(fx.threed.read(COUNT_REGISTER), 5);
    }

    #[test]
    fn mesh_draws_written_by_the_gpu_are_not_read_back() {
        for (offset, modified) in [
            (0x40, 0..2),
            // Only one of the words.
            (0x40, 0..1),
            (0x40, 1..2),
            // Across pages, which follow each other in physical memory.
            (PAGE_SIZE - 4, 0..2),
            (PAGE_SIZE - 4, 0..1),
            (PAGE_SIZE - 4, 1..2),
        ] {
            let mut fx = Fx::new();
            let va = PARAMS_VA + offset;
            let written = modified.start as u64 * 4;
            fx.write_by_gpu(va + written, &[6, 1][modified]);
            let calls = fx.draw(va, [3, 2]);
            assert_eq!(indirect_draw(&calls), (8, None, 1, 8, true));
            // A readback would have changed that.
            assert!(fx.is_modified(va + written, 4));
        }
    }

    #[test]
    fn mesh_draws_are_read_back_if_the_host_cannot_read_them() {
        // Physical memory is not contiguous between these pages.
        let mut fx = Fx::new();
        let va = PARAMS_VA + PARAMS_PAGES * PAGE_SIZE - 4;
        fx.write_by_gpu(va, &[6, 1]);
        assert_eq!(fx.draw(va, [3, 2]), one_batch(&[(1, 6)]));
        assert!(!fx.is_modified(va, 8));

        // The first task is somewhere else.
        let mut fx = Fx::new();
        let addresses = [PARAMS_VA, PARAMS_VA + 0x80];
        fx.write_by_gpu(addresses[0], &[6]);
        fx.write_by_gpu(addresses[1], &[1]);
        assert_eq!(fx.draw_from(addresses, [3, 2]), one_batch(&[(1, 6)]));

        // Or nowhere.
        let mut fx = Fx::new();
        fx.write_by_gpu(PARAMS_VA, &[6]);
        assert_eq!(
            fx.draw_from([PARAMS_VA, u64::MAX], [3, 2]),
            one_batch(&[(2, 6)])
        );
    }

    /// Nothing but the epoch tells that shaders wrote through the address of a buffer.
    #[test]
    fn mesh_draws_do_not_take_what_was_fetched_after_raw_writes() {
        use std::sync::atomic::Ordering;

        use crate::memory::buffer::BufferRendererOps;
        use crate::memory::buffer::tests_support::{MockContextOps, MockRendererOps};

        for is_exposed in [false, true] {
            let mut fx = Fx::new();
            let renderer = Arc::new(MockRendererOps::new());
            let context = Arc::new(MockContextOps::new());
            context.is_gpu_thread.store(true, Ordering::Relaxed);
            fx.bc = BufferCache::new(renderer.clone(), Arc::clone(&fx.phys), context.clone());
            fx.bc
                .create_buffer(PARAMS_PA, 2 * PAGE_SIZE, BufferStage::Compute);
            let buffer = fx.bc.find_buffer_arc(PARAMS_PA, 2 * PAGE_SIZE);
            let buffer = buffer.expect("buffer exists");
            buffer.synchronize_memory(PARAMS_PA, 2 * PAGE_SIZE);
            if is_exposed {
                fx.bc.expose_buffer_to_bda(&buffer);
            }
            assert!(!fx.is_modified(PARAMS_VA, 8));
            assert_eq!(fx.draw(PARAMS_VA, [3, 2]), one_batch(&[(2, 3)]));

            let words: Vec<u8> = [6i32, 1].into_iter().flat_map(i32::to_le_bytes).collect();
            renderer.set_buffer_data(buffer.handle(), 0, &words);
            context.bda_write_epoch.fetch_add(1, Ordering::Release);
            assert_eq!(fx.is_modified(PARAMS_VA, 8), is_exposed);
            let calls = fx.draw(PARAMS_VA, [3, 2]);
            if !is_exposed {
                assert_eq!(calls, one_batch(&[(2, 3)]));
                continue;
            }
            assert_eq!(indirect_draw(&calls), (8, None, 1, 8, true));
            assert_eq!(renderer.get_buffer_data(buffer.handle(), 0, 8), words);

            // The first task is on a page that is not next to the one of the count, so the
            // host cannot read both.
            let addresses = [PARAMS_VA, PARAMS_VA + PARAMS_PAGES * PAGE_SIZE];
            assert_eq!(fx.draw_from(addresses, [3, 2]), one_batch(&[(2, 6)]));
            assert!(!fx.is_modified(PARAMS_VA, 4));
        }
    }

    #[test]
    fn mesh_draws_without_a_mesh_shader_are_read_back() {
        let mut fx = Fx::new();
        // The state of the last draw still has the mesh shader.
        assert_eq!(fx.draw(PARAMS_VA, [3, 2]), one_batch(&[(2, 3)]));
        fx.disable_mesh_shader();
        assert!(fx.threed.draw_state().ampere_mesh.is_some());
        assert!(!fx.threed.is_mesh_shader_enabled());

        fx.write_by_gpu(PARAMS_VA, &[6, 1]);
        fx.write_by_gpu(COUNT_VA, &[1]);
        let _ = recording::take();
        assert_eq!(fx.draw(PARAMS_VA, [3, 2]), [MeshCall::UpdateState]);
        fx.write_by_gpu(PARAMS_VA, &[7, 2]);
        let draws = MultiDraw::new(9, &[(0, 0), (0, 0)]);
        assert_eq!(fx.multi_draw(&draws), [MeshCall::UpdateState]);

        let drawn: Vec<(i32, i32)> = recording::take()
            .into_iter()
            .filter_map(|call| match call {
                PipelineCall::Draw {
                    vertex_count,
                    first_vertex,
                    ..
                } => Some((first_vertex, vertex_count)),
                _ => None,
            })
            .collect();
        assert_eq!(drawn, [(1, 6), (2, 7)]);
    }

    #[test]
    fn multi_mesh_draws_written_by_the_gpu_are_not_read_back() {
        let entries = [(0, 5), (5, 3), (8, 1), (9, 4)];
        for padding_words in [0, 1, 3] {
            let stride = 8 + 4 * padding_words;
            // The draw count that was fetched only means something if the GPU did not
            // write another one.
            for (is_count_modified, modified_entry, fetched_count, draw_count) in [
                (true, None, 0, 4),
                (true, Some(3), 0, 4),
                (false, Some(0), 100, 4),
                (false, Some(2), 3, 3),
            ] {
                let mut fx = Fx::new();
                if is_count_modified {
                    fx.write_by_gpu(COUNT_VA, &[2]);
                }
                if let Some(entry) = modified_entry {
                    fx.write_by_gpu(PARAMS_VA + entry * stride as u64, &[7, 7]);
                }
                let draws = MultiDraw {
                    padding_words,
                    ..MultiDraw::new(fetched_count, &entries)
                };
                let calls = fx.multi_draw(&draws);
                let size = (draw_count - 1) * stride + 8;
                assert_eq!(
                    indirect_draw(&calls),
                    (size, Some(4), draw_count, stride, true)
                );
                assert_eq!(fx.is_modified(COUNT_VA, 4), is_count_modified);
                assert_eq!(
                    fx.is_modified(PARAMS_VA, size as u64),
                    modified_entry.is_some()
                );
            }
        }

        // An entry that is not among the draws does not matter.
        let mut fx = Fx::new();
        fx.write_by_gpu(PARAMS_VA + 3 * 8, &[7, 7]);
        let calls = fx.multi_draw(&MultiDraw::new(3, &entries));
        assert_eq!(calls, one_batch(&entries[..3]));
    }

    #[test]
    fn multi_mesh_draws_are_read_back_if_the_host_cannot_read_them() {
        let entries = [(0, 5), (5, 3), (8, 1), (9, 4)];
        let written = [(1, 6), (7, 2), (3, 3), (4, 8)];
        let written_words = MultiDraw::new(0, &written).words();

        // The entries are for the draws from the first one on.
        let mut fx = Fx::new();
        fx.write_by_gpu(COUNT_VA, &[12]);
        fx.write_by_gpu(PARAMS_VA, &written_words);
        let draws = MultiDraw {
            start_draw: 10,
            max_draw_count: 14,
            ..MultiDraw::new(0, &entries)
        };
        assert_eq!(fx.multi_draw(&draws), one_batch(&written[..2]));
        assert!(!fx.is_modified(COUNT_VA, 4));

        // The third entry is somewhere else in memory.
        let mut fx = Fx::new();
        fx.write_by_gpu(COUNT_VA, &[3]);
        fx.write_by_gpu(PARAMS_VA, &written_words[..4]);
        let draws = MultiDraw {
            split_at: 16,
            ..MultiDraw::new(0, &entries)
        };
        let drawn = [written[0], written[1], entries[2]];
        assert_eq!(fx.multi_draw(&draws), one_batch(&drawn));

        // No draws at all.
        let mut fx = Fx::new();
        fx.write_by_gpu(COUNT_VA, &[0]);
        assert_eq!(fx.multi_draw(&draws), []);
        for max_draw_count in [0, -1] {
            let draws = MultiDraw {
                max_draw_count,
                ..MultiDraw::new(0, &entries)
            };
            assert_eq!(Fx::new().multi_draw(&draws), []);
        }
    }

    #[test]
    fn more_indirect_mesh_draws_than_the_gpu_runs_are_read_back() {
        let entries: Vec<(i32, i32)> = (0..40).map(|n| (n, 1 + n)).collect();
        let mut fx = Fx::new();
        fx.write_by_gpu(COUNT_VA, &[34]);
        let calls = fx.multi_draw(&MultiDraw::new(0, &entries));
        assert_eq!(indirect_draw(&calls), (40 * 8, Some(4), 40, 8, false));
        assert!(!fx.is_modified(COUNT_VA, 4));
    }

    #[test]
    fn multi_mesh_draws_written_by_the_cpu_share_one_state_update() {
        let entries: Vec<(i32, i32)> = (0..40).map(|n| (10 * n, 1 + n)).collect();
        for (padding_words, draw_count, drawn) in [(0, 40, 40), (2, 100, 40), (1, 7, 7)] {
            let mut fx = Fx::new();
            let draws = MultiDraw {
                padding_words,
                ..MultiDraw::new(draw_count, &entries)
            };
            assert_eq!(fx.multi_draw(&draws), one_batch(&entries[..drawn]));
            // The macro leaves the last draw behind.
            let (first, count) = entries[drawn - 1];
            assert_eq!(fx.threed.read(FIRST_REGISTER), first);
            assert_eq!(fx.threed.read(COUNT_REGISTER), count);
        }

        // Fewer entries than there should be.
        let draws = MultiDraw {
            max_draw_count: 50,
            ..MultiDraw::new(50, &entries[..3])
        };
        assert_eq!(Fx::new().multi_draw(&draws), one_batch(&entries[..3]));
        // And not from the first draw on.
        let draws = MultiDraw {
            start_draw: 2,
            max_draw_count: 4,
            ..MultiDraw::new(50, &entries[..3])
        };
        assert_eq!(Fx::new().multi_draw(&draws), one_batch(&entries[..2]));
        assert_eq!(Fx::new().multi_draw(&MultiDraw::new(0, &entries)), []);
    }

    /// The maximum draw count and the padding that the macro gets can be anything.
    #[test]
    fn indirect_count_draws_are_limited_to_their_entries() {
        for (name, entry_words) in [
            (MacroHleFunctionName::MultiDrawElementsIndirectCount, 5),
            (MacroHleFunctionName::MultiDrawArraysIndirectCount, 4),
        ] {
            // The first draw, the end of the draws, the words between entries, the words
            // of entries that there are, and the draws and the stride that this results in.
            for (start, end, padding, words, draws) in [
                (0, 3, 0, 3 * entry_words, Some((3, 0))),
                (0, 2, 0, 3 * entry_words, Some((2, 0))),
                (0, 3, 2, 3 * entry_words + 4, Some((3, 2))),
                // There is padding after the last entry too.
                (0, 9, 2, 3 * entry_words + 6, Some((3, 2))),
                (0, i32::MAX, 0, 3 * entry_words, Some((3, 0))),
                (0, i32::MAX, 2, 3 * entry_words + 4, Some((3, 2))),
                // The third entry is incomplete.
                (0, i32::MAX, 0, 3 * entry_words - 1, Some((2, 0))),
                (0, 3, -1, 3 * entry_words, Some((3, 0))),
                (0, 3, i32::MIN, 3 * entry_words, Some((3, 0))),
                // All but the first entry would be beyond the arguments.
                (0, 3, 0x1000_0000, 3 * entry_words, Some((1, 0x1000_0000))),
                // The stride does not fit into an `i32`.
                (0, 3, i32::MAX, 3 * entry_words, None),
                (0, i32::MAX, 0, entry_words - 1, None),
                (0, 0, 0, 3 * entry_words, None),
                (0, i32::MIN, 0, 3 * entry_words, None),
                (i32::MIN, i32::MAX, 0, 3 * entry_words, None),
                // The draw count is 12.
                (10, i32::MAX, 0, 3 * entry_words, Some((2, 0))),
                (12, i32::MAX, 0, 3 * entry_words, None),
            ] {
                let mut fx = Fx::new();
                fx.phys.write_untracked(COUNT_PA, &12i32.to_le_bytes());
                let direct = |word| FifoWord::new(u64::MAX, word);
                let mut args = VecDeque::from([
                    direct(end),
                    direct(4),
                    direct(padding),
                    FifoWord::new(COUNT_VA, 12),
                ]);
                let entries = (PARAMS_VA..).step_by(4).take(words);
                args.extend(entries.map(|va| FifoWord::new(va, 1)));
                let calls = fx.run(name, direct(start), args);

                let case = (name, start, end, padding, words);
                let Some((draw_count, padding)) = draws else {
                    assert_eq!(calls, [], "{case:?}");
                    continue;
                };
                let entry_size = entry_words as i32 * 4;
                let stride = entry_size + 4 * padding;
                let size = (draw_count - 1) * stride + entry_size;
                let MeshCall::DrawIndirect {
                    commands,
                    max_draw_count,
                    stride: drawn_stride,
                    ..
                } = calls[1]
                else {
                    panic!("expected an indirect draw for {case:?}: {calls:?}");
                };
                assert_eq!(
                    (commands.size, max_draw_count, drawn_stride),
                    (size, draw_count, stride),
                    "{case:?}"
                );
            }
        }
    }

    #[test]
    fn skipped_mesh_draws_do_not_update_the_state() {
        let mut fx = Fx::new();
        // `Never`
        fx.threed.write_plain_fast(0x1558, 0);
        let entries = [(0, 1), (1, 2)];
        assert_eq!(fx.multi_draw(&MultiDraw::new(2, &entries)), []);
        fx.write_by_gpu(COUNT_VA, &[2]);
        assert_eq!(fx.multi_draw(&MultiDraw::new(2, &entries)), []);
        assert!(fx.is_modified(COUNT_VA, 4));
    }
}
