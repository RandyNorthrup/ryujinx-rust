// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU General Purpose FIFO class.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.GPFifo.GPFifoClass`.
//!
//! Handles FIFO register writes for semaphore operations, syncpoint
//! operations, MME macro loading and execution, and barrier commands.

use ryujinx_common::hash::Hash128;
use ryujinx_graphics_device::{DeviceState, IDeviceState};
use ryujinx_graphics_gal::Capabilities;

/// Whether per-macro diagnostics are enabled (`RYUJINX_DIAG_STATS=1`).
fn diag_mme_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

static MME2_DIAG_HLE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MME2_DIAG_INTERP_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MME2_DIAG_INTERP_SLOTS: [std::sync::atomic::AtomicU64; MACROS_COUNT] =
    [const { std::sync::atomic::AtomicU64::new(0) }; MACROS_COUNT];

/// Prints Ampere `MMEv2` HLE vs interpreter call breakdown when `RYUJINX_DIAG_STATS`
/// is enabled and at least one macro executed via the interpreter.
pub(crate) fn dump_mme2_hle_diag() {
    if !diag_mme_enabled() {
        return;
    }
    use std::sync::atomic::Ordering;
    let interp_calls = MME2_DIAG_INTERP_CALLS.load(Ordering::Relaxed);
    if interp_calls == 0 {
        return;
    }
    let hle_calls = MME2_DIAG_HLE_CALLS.load(Ordering::Relaxed);
    let mut top5: Vec<(usize, u64)> = (0..MACROS_COUNT)
        .filter_map(|i| {
            let c = MME2_DIAG_INTERP_SLOTS[i].load(Ordering::Relaxed);
            (c > 0).then_some((i, c))
        })
        .collect();
    top5.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
    top5.truncate(5);
    let top5_str: Vec<String> = top5
        .iter()
        .map(|&(slot, calls)| format!("{slot:#04x}:{calls}"))
        .collect();
    eprintln!(
        "[diag-mme2-hle] hle_calls={hle_calls} interp_calls={interp_calls} top5=[{}]",
        top5_str.join(", "),
    );
}

use crate::class_id::ClassId;
use crate::engine::gpfifo::gpfifo_class_state::GpFifoClassState;
use crate::engine::gpfifo::gpfifo_class_state_enums::{
    SemaphoredFormat, SemaphoredOperation, SemaphoredReduction, SemaphoredReleaseSize,
    SyncpointbOperation,
};
use crate::engine::gpfifo::{CompressedMethod, SecOp};
use crate::engine::mme::{
    Macro, MacroHleFunctionName, MacroStartResult, Mme2SharedState, Mme2Target, RegisterWindow,
};
use crate::memory::MemoryManager;
use crate::synchronization::{SynchronizationManager, try_decode_syncpt_shim};

/// Number of macro slots.
const MACROS_COUNT: usize = 0x80;

/// Size of macro code memory (256 * 256 words).
const MACRO_CODE_SIZE: usize = 256 * 256;

/// Returns `true` when `func` is a subchannel-0 HLE macro (Tier 0/1/2
/// state/UBO/shader macros and Tier-3 direct/indirect draw and clear macros)
/// that can run directly inline inside [`ThreeDClass::write_packets_with_deps_va`]
/// without breaking the subchannel-0 burst when its full packet resides inside
/// the current command buffer.
///
/// [`ThreeDClass::write_packets_with_deps_va`]: crate::engine::threed::ThreeDClass::write_packets_with_deps_va
#[inline]
const fn is_fast_sub0_hle(func: MacroHleFunctionName) -> bool {
    matches!(
        func,
        MacroHleFunctionName::NoOp
            | MacroHleFunctionName::AmpereWriteDram1
            | MacroHleFunctionName::AmpereWriteDram2
            | MacroHleFunctionName::AmpereWriteDramBulk
            | MacroHleFunctionName::AmpereUpdateUniformBufferState
            | MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu
            | MacroHleFunctionName::UpdateUniformBufferState
            | MacroHleFunctionName::UpdateUniformBufferStateCbu
            | MacroHleFunctionName::UpdateUniformBufferStateCbuV2
            | MacroHleFunctionName::UpdateColorMasks
            | MacroHleFunctionName::UpdateBlendState
            | MacroHleFunctionName::AmpereSetVertexAttribs
            | MacroHleFunctionName::AmpereSetVertexBuffers
            | MacroHleFunctionName::AmpereSetBlendSwizzle
            | MacroHleFunctionName::AmpereSetClearBlitState
            | MacroHleFunctionName::AmpereSetRtControl
            | MacroHleFunctionName::AmpereSetRasterStateFlag
            | MacroHleFunctionName::AmpereSetRenderEnableFlag
            | MacroHleFunctionName::AmpereUpdateMaskedStateFlag
            | MacroHleFunctionName::AmpereSetClipDistances
            | MacroHleFunctionName::AmpereUpdateTscCache
            | MacroHleFunctionName::AmpereSetRenderEnableCondition
            | MacroHleFunctionName::AmpereUnbindShaderProgram
            | MacroHleFunctionName::ConditionalRenderCompare
            | MacroHleFunctionName::BindUniformBuffer
            | MacroHleFunctionName::AmpereBindUniformBuffer
            | MacroHleFunctionName::AmpereBindShaderProgram
            | MacroHleFunctionName::BindShaderProgram
            | MacroHleFunctionName::AmpereClearSurfaceLayered
            | MacroHleFunctionName::AmpereDrawArrays
            | MacroHleFunctionName::AmpereDrawArraysIndirect
            | MacroHleFunctionName::AmpereDrawMeshTasks
            | MacroHleFunctionName::AmpereDrawMeshTasksIndirect
            | MacroHleFunctionName::AmpereMultiDrawElementsIndirectCount
            | MacroHleFunctionName::AmpereMultiDrawMeshTasksIndirectCount
            | MacroHleFunctionName::ClearColor
            | MacroHleFunctionName::ClearDepthStencil
            | MacroHleFunctionName::DrawArrays
            | MacroHleFunctionName::DrawArraysIndirect
            | MacroHleFunctionName::DrawArraysInstanced
            | MacroHleFunctionName::DrawElements
            | MacroHleFunctionName::DrawElementsIndirect
            | MacroHleFunctionName::DrawElementsInstanced
            | MacroHleFunctionName::MultiDrawArraysIndirectCount
            | MacroHleFunctionName::MultiDrawElementsIndirectCount
    )
}

/// Register byte offsets that trigger handler callbacks.
mod offsets {
    /// Set object (subchannel class binding).
    pub const SET_OBJECT: i32 = 0x00;
    /// Semaphore D register (operation/flags).
    pub const SEMAPHORED: i32 = 0x1C;
    /// Set reference register.
    pub const SET_REFERENCE: i32 = 0x50;
    /// Ampere GPFIFO semaphore execute register (`NVC76F_SEM_EXECUTE`).
    pub const SEM_EXECUTE: i32 = 0x6C;
    /// Syncpoint B register (operation/index).
    pub const SYNCPOINTB: i32 = 0x74;
    /// Ampere GPFIFO wait-for-idle register (`NVC76F_WFI`).
    pub const WFI: i32 = 0x78;
    /// Wait-for-idle register.
    pub const WAIT_FOR_IDLE: i32 = 0x110;
    /// Load MME instruction RAM pointer register.
    pub const LOAD_MME_INSTRUCTION_RAM_POINTER: i32 = 0x114;
    /// Load MME instruction RAM register.
    pub const LOAD_MME_INSTRUCTION_RAM: i32 = 0x118;
    /// Load MME start address RAM register.
    pub const LOAD_MME_START_ADDRESS_RAM: i32 = 0x120;
    /// Set MME shadow RAM control register.
    pub const SET_MME_SHADOW_RAM_CONTROL: i32 = 0x124;
}

/// Classification of a GPFIFO class method (`< 0x60`, outside Ampere report
/// semaphore `0x56..=0x5a`) for inline execution inside a subchannel-0 burst.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InlineFifoKind {
    /// Side-effect-free FIFO register write (`NOP`, `NO_OPERATION`,
    /// `SEMAPHORE_A/B/C`, `SEM_ADDR/PAYLOAD`, `SYNCPOINT_A`, `SET_OBJECT` once
    /// Ampere mode is active, etc.) — pure `fifo_class.state.write`.
    PlainState,
    /// `SET_MME_SHADOW_RAM_CONTROL` (`0x49` / byte `0x124`): stores into FIFO
    /// state and updates `ThreeDClass::set_shadow_ram_control`.
    ShadowRamControl,
    /// `WFI` (`0x1e` / byte `0x78`) or `WAIT_FOR_IDLE` (`0x44` / byte `0x110`):
    /// marks a pending sync, drains deferred draws, and issues a pipeline
    /// barrier + shader data cache invalidation.
    WaitForIdle,
    /// Must break out to `GPFifoProcessor` (`SEMAPHORED`, `SET_REFERENCE`,
    /// `SEM_EXECUTE`, `SYNCPOINTB`, `LOAD_MME_*`, initial `SET_OBJECT`, or
    /// outside `< 0x60`).
    Break,
}

/// Action to perform after a syncpoint register write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncpointbAction {
    /// Wait on a syncpoint.
    Wait {
        /// Syncpoint ID.
        id: u32,
        /// Threshold value.
        threshold: u32,
    },
    /// Increment a syncpoint (and refresh textures).
    Increment {
        /// Syncpoint ID.
        id: u32,
    },
    /// No action (unknown operation).
    None,
}

/// Action to perform after a register write to FIFO class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FifoRegisterAction {
    /// Semaphore operation was handled internally.
    Semaphored,
    /// Semaphore acquire is not yet satisfied; caller should yield this channel
    /// so other channels can make progress and release the semaphore.
    SemaphoreBlocked(SemaphoreWait),
    /// Syncpoint operation needs external dispatch.
    Syncpointb(SyncpointbAction),
    /// Wait-for-idle: caller should barrier and perform deferred draws.
    WaitForIdle,
    /// Set reference: caller should command buffer barrier and host sync.
    SetReference,
    /// Shadow RAM control changed.
    SetMmeShadowRamControl(i32),
    /// Channel switched to Ampere (`0xC797`/`0xC7C0`/`0xC7B5`) engine mode.
    SetAmpereMode(bool),
    /// No special handler.
    None,
}

/// Controls how unsatisfied GPU semaphore acquires behave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemaphoreAcquireMode {
    /// Return [`FifoRegisterAction::SemaphoreBlocked`] immediately so
    /// `GPFifoDevice` can cooperatively dispatch other channels.
    Yield,
    /// Step past a timed-out semaphore (logging when traced).
    ForceStep,
    /// Legacy bounded blocking wait (up to 50 ms) used by non-yieldable callers.
    BlockingWait,
}

/// How a semaphore acquire compares memory to its payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcquireCondition {
    /// Memory equals the payload.
    Equal,
    /// Memory is at least the payload, both unsigned.
    GreaterOrEqual,
    /// Memory is at least the payload, as a counter that may wrap around.
    CircularGreaterOrEqual,
    /// Memory shares a set bit with the payload.
    And,
    /// Memory shares no set bit with the payload.
    Nor,
}

/// What a semaphore acquire waits for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemaphoreWait {
    /// GPU virtual address of the semaphore.
    address: u64,
    /// Payload, zero-extended if the semaphore has 32 bits.
    payload: u64,
    /// Whether the semaphore has 64 bits.
    is_64bit: bool,
    condition: AcquireCondition,
}

impl SemaphoreWait {
    /// Reads the semaphore, zero-extended if it has 32 bits.
    ///
    /// If `tracked`, guest memory is updated first with what the GPU wrote to it.
    fn read(&self, memory: &MemoryManager, tracked: bool) -> u64 {
        // SAFETY: Any bit pattern is a valid integer.
        unsafe {
            if self.is_64bit {
                memory.read_val(self.address, tracked)
            } else {
                u64::from(memory.read_val::<u32>(self.address, tracked))
            }
        }
    }

    /// Whether the acquire succeeds if the semaphore holds `value`.
    const fn accepts(&self, value: u64) -> bool {
        match self.condition {
            AcquireCondition::Equal => value == self.payload,
            AcquireCondition::GreaterOrEqual => value >= self.payload,
            AcquireCondition::CircularGreaterOrEqual => {
                let distance = value.wrapping_sub(self.payload);
                if self.is_64bit {
                    distance <= i64::MAX as u64
                } else {
                    distance as u32 <= i32::MAX as u32
                }
            }
            AcquireCondition::And => (value & self.payload) != 0,
            AcquireCondition::Nor => (value & self.payload) == 0,
        }
    }

    /// Whether the acquire would succeed right now, going by guest memory alone.
    #[must_use]
    pub fn is_satisfied(&self, memory: &MemoryManager) -> bool {
        !memory.is_mapped(self.address) || self.accepts(self.read(memory, false))
    }

    /// Whether the acquire would succeed once guest memory has what the GPU wrote
    /// to the semaphore. Meant for when [`Self::is_satisfied`] says no.
    ///
    /// Waits for the GPU if it wrote to these very bytes. Otherwise this only
    /// costs a look at the tracking state of the page, even if the GPU wrote to
    /// something else in there.
    #[must_use]
    pub fn is_satisfied_by_gpu_write(&self, memory: &MemoryManager) -> bool {
        !memory.is_mapped(self.address) || self.accepts(self.read(memory, true))
    }
}

/// Internal outcome of a FIFO semaphore operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SemaphoreOutcome {
    Done,
    IncrementSyncpt(u32),
    Blocked(SemaphoreWait),
}

/// GPU General Purpose FIFO class.
///
/// Manages FIFO register state, semaphore operations, syncpoints,
/// and MME macro code/addresses.
pub struct GPFifoClass {
    /// Backing register state.
    state: DeviceState<GpFifoClassState>,
    /// Whether a host sync creation is pending after `WaitForIdle`.
    create_sync_pending: bool,
    /// Whether this channel has bound a Turing/Ampere (`0xC5xx`/`0xC7xx`) class.
    is_ampere: bool,
    /// Word write cursor into `macro_code` for 96-bit Ampere `MMEv2` uploads.
    mme2_write_word_ptr: usize,
    /// Channel-shared `MMEv2` Data RAM and DMA register state.
    mme2_shared: Mme2SharedState,
    /// Macro program slots.
    macros: Vec<Macro>,
    /// Cached fast subchannel-0 HLE function per macro slot, populated on first
    /// HLE execution and cleared on slot reload.
    fast_sub0_hle: [MacroHleFunctionName; MACROS_COUNT],
    /// Bitmask of macro slots with a pending execution started via
    /// [`Self::mme_start_with_va`] not yet consumed by `execute_pending_hle*`
    /// or `call_mme*`.
    pending_macros: u128,
    /// Bitmask of macro slots whose internal FIFO currently holds queued
    /// arguments, allowing O(1) inline-eligibility checks without touching
    /// `self.macros[index]`.
    queued_args_macros: u128,
    /// Bitmask of macro slots that have already been prepared and matched no
    /// HLE function, eligible for inline non-HLE execution inside subchannel-0
    /// bursts.
    non_hle_sub0: u128,
    /// Macro code memory.
    macro_code: Vec<i32>,
    /// Changes whenever `macro_code` does.
    macro_code_epoch: u64,
    /// Per-slot Ampere `MMEv2` call counts when `RYUJINX_DIAG_STATS=1`.
    diag_mme2_calls: [u64; MACROS_COUNT],
    /// Cumulative Ampere `MMEv2` HLE call count when `RYUJINX_DIAG_STATS=1`.
    diag_mme2_hle_calls: u64,
    /// Per-slot Ampere `MMEv2` cumulative execution time (ns) when `RYUJINX_DIAG_STATS=1`.
    diag_mme2_ns: [u64; MACROS_COUNT],
    /// Per-slot Ampere `MMEv2` total pushed FIFO arguments when `RYUJINX_DIAG_STATS=1`.
    diag_mme2_args: [u64; MACROS_COUNT],
    /// Per-slot highest loaded macro instruction count (uploaded word count / 3).
    diag_mme2_loaded_insts: usize,
    /// Per-slot Maxwell `MMEv1` statistics when `RYUJINX_DIAG_STATS=1`.
    diag_mme1: Vec<Mme1SlotStats>,
}

/// Executions of an `MMEv1` macro without an HLE implementation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Mme1SlotStats {
    calls: u64,
    /// Time spent in total, and without the engine work the macro caused.
    total_ns: u64,
    exclusive_ns: u64,
}

/// Target that measures the time spent on anything but plain register accesses.
struct TimedTarget<'a, S> {
    target: &'a mut S,
    engine_ns: u64,
}

/// The bytes of macro code, whose hash is what identifies a macro.
fn words_as_bytes(words: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding, and any alignment is enough for bytes.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) }
}

/// Nanoseconds since `start`.
fn elapsed_ns(start: std::time::Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

impl<S: Mme2Target> IDeviceState for TimedTarget<'_, S> {
    #[inline]
    fn read(&self, offset: i32) -> i32 {
        self.target.read(offset)
    }

    #[inline]
    fn write(&mut self, offset: i32, data: i32) {
        if !self.target.try_write_plain(offset, data) {
            let start = std::time::Instant::now();
            self.target.write(offset, data);
            self.engine_ns += elapsed_ns(start);
        }
    }
}

impl<S: Mme2Target> Mme2Target for TimedTarget<'_, S> {
    fn register_window(&mut self) -> Option<RegisterWindow> {
        self.target.register_window()
    }
}

impl Drop for GPFifoClass {
    fn drop(&mut self) {
        if !diag_mme_enabled() {
            return;
        }
        self.log_mme1_stats();
        if !self.is_ampere {
            return;
        }
        let total_calls: u64 = self.diag_mme2_calls.iter().sum();
        if total_calls == 0 {
            return;
        }
        let mut starts: Vec<usize> = self
            .macros
            .iter()
            .map(Macro::position)
            .filter(|&p| p > 0)
            .collect();
        starts.push(0);
        if self.diag_mme2_loaded_insts > 0 {
            starts.push(self.diag_mme2_loaded_insts);
        }
        starts.sort_unstable();
        starts.dedup();

        let mut hot: Vec<(usize, u64, u64, u64)> = (0..MACROS_COUNT)
            .filter_map(|i| {
                let c = self.diag_mme2_calls[i];
                (c > 0).then_some((i, c, self.diag_mme2_ns[i], self.diag_mme2_args[i]))
            })
            .collect();
        hot.sort_unstable_by_key(|a| std::cmp::Reverse(a.2));

        let mut top5: Vec<(usize, u64)> = (0..MACROS_COUNT)
            .filter_map(|i| {
                let c = self.diag_mme2_calls[i];
                (c > 0).then_some((i, c))
            })
            .collect();
        top5.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
        top5.truncate(5);
        let top5_str: Vec<String> = top5
            .iter()
            .map(|&(slot, calls)| format!("{slot:#04x}:{calls}"))
            .collect();
        eprintln!(
            "[diag-mme2-hle] hle_calls={} interp_calls={total_calls} top5=[{}]",
            self.diag_mme2_hle_calls,
            top5_str.join(", "),
        );

        let total_ms = self.diag_mme2_ns.iter().sum::<u64>() as f64 / 1e6;
        eprintln!(
            "[diag-mme2] total_calls={total_calls} total={total_ms:.1}ms unique_slots={} loaded_insts={}",
            hot.len(),
            self.diag_mme2_loaded_insts,
        );
        let total_insts = self.macro_code.len() / 3;
        let dump_all = std::env::var_os("RYUJINX_DIAG_MME2_DUMP").is_some();
        for (rank, &(slot, calls, ns, args)) in hot.iter().take(20).enumerate() {
            let pos = self.macros[slot].position();
            let next_pos = starts
                .iter()
                .copied()
                .find(|&p| p > pos)
                .unwrap_or_else(|| (pos + 64).min(total_insts));
            let inst_len = next_pos.saturating_sub(pos).min(256);
            let w_start = pos.saturating_mul(3).min(self.macro_code.len());
            let w_end = (w_start + inst_len.saturating_mul(3)).min(self.macro_code.len());
            let slice = &self.macro_code[w_start..w_end];
            let bytes = words_as_bytes(slice);
            let hash = Hash128::compute(bytes);
            let mut preview = [0u32; 6];
            for (i, w) in slice.iter().take(6).enumerate() {
                preview[i] = *w as u32;
            }
            let avg_args = args as f64 / calls.max(1) as f64;
            eprintln!(
                "[diag-mme2]   slot={slot:#04x} pos={pos} insts={inst_len} bytes={} calls={calls} avg_args={avg_args:.1} time={:.1}ms hash=({:#018x},{:#018x}) w0..5=[{:#010x},{:#010x},{:#010x},{:#010x},{:#010x},{:#010x}]",
                bytes.len(),
                ns as f64 / 1e6,
                hash.low,
                hash.high,
                preview[0],
                preview[1],
                preview[2],
                preview[3],
                preview[4],
                preview[5],
            );
            if (dump_all && calls >= 100 && inst_len <= 64)
                || (rank < 3 && ns >= 50_000_000 && inst_len <= 40)
            {
                let mut words_s = String::new();
                for w in slice {
                    use core::fmt::Write as _;
                    let _ = write!(words_s, "{:#010x},", *w as u32);
                }
                eprintln!("[diag-mme2-code] slot={slot:#04x} insts={inst_len} words=[{words_s}]");
            }
        }
    }
}

impl GPFifoClass {
    /// Creates a new FIFO class instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: DeviceState::new(),
            create_sync_pending: false,
            is_ampere: false,
            mme2_write_word_ptr: 0,
            mme2_shared: Mme2SharedState::new(),
            macros: (0..MACROS_COUNT).map(|_| Macro::new(0)).collect(),
            fast_sub0_hle: [MacroHleFunctionName::None; MACROS_COUNT],
            pending_macros: 0,
            queued_args_macros: 0,
            non_hle_sub0: 0,
            macro_code: vec![0; MACRO_CODE_SIZE],
            macro_code_epoch: 0,
            diag_mme2_calls: [0; MACROS_COUNT],
            diag_mme2_hle_calls: 0,
            diag_mme2_ns: [0; MACROS_COUNT],
            diag_mme2_args: [0; MACROS_COUNT],
            diag_mme2_loaded_insts: 0,
            diag_mme1: vec![Mme1SlotStats::default(); MACROS_COUNT],
        }
    }

    /// Returns whether this channel is operating in Turing/Ampere mode.
    #[must_use]
    pub const fn is_ampere(&self) -> bool {
        self.is_ampere
    }

    /// Shared reference to channel-shared `MMEv2` Data RAM and DMA state.
    #[must_use]
    pub const fn mme2_shared(&self) -> &Mme2SharedState {
        &self.mme2_shared
    }

    /// Mutable reference to channel-shared `MMEv2` Data RAM and DMA state.
    pub const fn mme2_shared_mut(&mut self) -> &mut Mme2SharedState {
        &mut self.mme2_shared
    }

    /// Classifies GPFIFO method `method` (`< 0x60`) for inline execution inside
    /// a subchannel-0 burst without bouncing out to `GPFifoProcessor`.
    #[inline]
    #[must_use]
    pub(crate) const fn inline_fifo_kind(method: usize, is_ampere: bool) -> InlineFifoKind {
        if method >= 0x60 || matches!(method, 0x56..=0x5a) {
            return InlineFifoKind::Break;
        }
        match method {
            0x00 => {
                if is_ampere {
                    InlineFifoKind::PlainState
                } else {
                    InlineFifoKind::Break
                }
            }
            0x07 | 0x14 | 0x1b | 0x1d | 0x45 | 0x46 | 0x48 => InlineFifoKind::Break,
            0x1e | 0x44 => InlineFifoKind::WaitForIdle,
            0x49 => InlineFifoKind::ShadowRamControl,
            _ => InlineFifoKind::PlainState,
        }
    }

    /// Returns `true` when `header` is a GPFIFO packet (`method < 0x60`) whose
    /// entire touched register span can execute inline inside a subchannel-0
    /// burst without breaking out to `GPFifoProcessor`.
    #[inline]
    #[must_use]
    pub(crate) const fn can_inline_fifo_packet(header: CompressedMethod, is_ampere: bool) -> bool {
        let method = header.method_address() as usize;
        if method >= 0x60 {
            return false;
        }
        if matches!(header.sec_op(), SecOp::ImmdDataMethod) {
            return !matches!(
                Self::inline_fifo_kind(method, is_ampere),
                InlineFifoKind::Break
            );
        }
        let count = header.method_count() as usize;
        let span = match header.sec_op() {
            SecOp::IncMethod => count,
            SecOp::NonIncMethod => {
                if count > 0 {
                    1
                } else {
                    0
                }
            }
            SecOp::OneInc => {
                if count >= 2 {
                    2
                } else {
                    count
                }
            }
            _ => return false,
        };
        if method + span > 0x60 {
            return false;
        }
        let mut m = method;
        while m < method + span {
            if matches!(Self::inline_fifo_kind(m, is_ampere), InlineFifoKind::Break) {
                return false;
            }
            m += 1;
        }
        true
    }

    /// Returns `true` when `data` is an Ampere/Turing class ID for `SET_OBJECT`.
    #[inline]
    #[must_use]
    pub(crate) fn is_ampere_class_id(data: i32) -> bool {
        ClassId::is_ampere_class(data as u32)
    }

    /// Writes a side-effect-free GPFIFO register directly to FIFO state.
    #[inline]
    pub(crate) fn write_plain_register(&mut self, byte_offset: i32, data: i32) {
        self.state.write(byte_offset, data);
    }

    /// Records that a host sync creation is pending after an inline
    /// `WFI` / `WAIT_FOR_IDLE`.
    #[inline]
    pub(crate) const fn set_sync_pending(&mut self) {
        self.create_sync_pending = true;
    }

    /// Reads a register value.
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        self.state.read(offset)
    }

    /// Writes a register value and processes any associated callback.
    ///
    /// The returned [`FifoRegisterAction`] indicates what the caller
    /// (typically `GPFifoProcessor`) needs to do in response: barrier,
    /// syncpoint wait/increment, etc.
    ///
    /// For semaphore operations, the memory manager and timestamp are
    /// needed to perform reads/writes. Pass `None` for memory if the
    /// caller handles semaphore externally.
    pub fn write(
        &mut self,
        offset: i32,
        data: i32,
        memory: Option<&MemoryManager>,
        timestamp: u64,
    ) -> FifoRegisterAction {
        self.write_with_sem_mode(
            offset,
            data,
            memory,
            timestamp,
            SemaphoreAcquireMode::BlockingWait,
        )
    }

    /// Like [`Self::write`], with explicit semaphore acquire handling for
    /// cooperative multi-channel FIFO scheduling.
    pub fn write_with_sem_mode(
        &mut self,
        offset: i32,
        data: i32,
        memory: Option<&MemoryManager>,
        timestamp: u64,
        sem_mode: SemaphoreAcquireMode,
    ) -> FifoRegisterAction {
        self.state.write(offset, data);

        match offset {
            offsets::SET_OBJECT => {
                if ClassId::is_ampere_class(data as u32) && !self.is_ampere {
                    self.is_ampere = true;
                    FifoRegisterAction::SetAmpereMode(true)
                } else {
                    FifoRegisterAction::None
                }
            }
            offsets::SEMAPHORED => {
                if let Some(mem) = memory {
                    match self.semaphored(mem, timestamp, sem_mode) {
                        SemaphoreOutcome::Done => FifoRegisterAction::Semaphored,
                        SemaphoreOutcome::IncrementSyncpt(syncpt_id) => {
                            FifoRegisterAction::Syncpointb(SyncpointbAction::Increment {
                                id: syncpt_id,
                            })
                        }
                        SemaphoreOutcome::Blocked(wait) => {
                            FifoRegisterAction::SemaphoreBlocked(wait)
                        }
                    }
                } else {
                    FifoRegisterAction::Semaphored
                }
            }
            offsets::SEM_EXECUTE => {
                if let Some(mem) = memory {
                    match self.ampere_sem_execute(mem, timestamp, sem_mode) {
                        SemaphoreOutcome::Done => FifoRegisterAction::Semaphored,
                        SemaphoreOutcome::IncrementSyncpt(syncpt_id) => {
                            FifoRegisterAction::Syncpointb(SyncpointbAction::Increment {
                                id: syncpt_id,
                            })
                        }
                        SemaphoreOutcome::Blocked(wait) => {
                            FifoRegisterAction::SemaphoreBlocked(wait)
                        }
                    }
                } else {
                    FifoRegisterAction::Semaphored
                }
            }
            offsets::SYNCPOINTB => FifoRegisterAction::Syncpointb(self.decode_syncpointb()),
            offsets::WFI | offsets::WAIT_FOR_IDLE => {
                self.create_sync_pending = true;
                FifoRegisterAction::WaitForIdle
            }
            offsets::SET_REFERENCE => FifoRegisterAction::SetReference,
            offsets::LOAD_MME_INSTRUCTION_RAM_POINTER => {
                if self.is_ampere {
                    self.mme2_write_word_ptr = (data as u32 as usize).saturating_mul(3);
                }
                FifoRegisterAction::None
            }
            offsets::LOAD_MME_INSTRUCTION_RAM => {
                self.load_mme_instruction_ram(data);
                FifoRegisterAction::None
            }
            offsets::LOAD_MME_START_ADDRESS_RAM => {
                self.load_mme_start_address_ram(data);
                FifoRegisterAction::None
            }
            offsets::SET_MME_SHADOW_RAM_CONTROL => FifoRegisterAction::SetMmeShadowRamControl(data),
            _ => FifoRegisterAction::None,
        }
    }

    /// Returns the GPU VA of the CPU-visible memory semaphore that writing `data` to
    /// `offset` will release (as opposed to a syncpoint shim, which uses
    /// `HostSyncFlags::STRICT_SYNCPOINT`), or `None` if it does something else.
    ///
    /// Reductions count as well: they modify the semaphore without waiting for it.
    #[must_use]
    pub fn released_memory_semaphore(&self, offset: i32, data: i32) -> Option<u64> {
        let gpu_va = match offset {
            offsets::SEMAPHORED if matches!(data & 0x1F, 2 | 16) => self.semaphore_address(),
            offsets::SEM_EXECUTE if matches!(data & 0x7, 1 | 6) => {
                let st = self.state.state();
                (u64::from(st.reserved_60 & 0x1_FFFF) << 32)
                    | u64::from(st.reserved_5c & 0xFFFF_FFFC)
            }
            _ => return None,
        };
        try_decode_syncpt_shim(gpu_va).is_none().then_some(gpu_va)
    }

    /// Returns whether a host sync creation is pending.
    #[must_use]
    pub const fn is_sync_pending(&self) -> bool {
        self.create_sync_pending
    }

    /// Creates any pending syncs from `WaitForIdle`. Returns `true` if
    /// a sync was pending (and the caller should call `create_host_sync_if_needed`).
    pub const fn create_pending_syncs(&mut self) -> bool {
        if self.create_sync_pending {
            self.create_sync_pending = false;
            true
        } else {
            false
        }
    }

    /// Returns a reference to the macro code array.
    #[must_use]
    pub fn macro_code(&self) -> &[i32] {
        &self.macro_code
    }

    // ---------------------------------------------------------------
    // Semaphore
    // ---------------------------------------------------------------

    /// Computes the 40-bit GPU virtual address for the semaphore.
    fn semaphore_address(&self) -> u64 {
        let upper = u64::from(self.state.state().semaphore_a & 0xFF);
        let lower = u64::from(self.state.state().semaphore_b & 0xFFFF_FFFC);
        (upper << 32) | lower
    }

    /// Extracts the semaphore operation from the Semaphored register.
    const fn semaphored_operation(&self) -> Option<SemaphoredOperation> {
        match self.state.state().semaphore_d & 0x1F {
            1 => Some(SemaphoredOperation::Acquire),
            2 => Some(SemaphoredOperation::Release),
            4 => Some(SemaphoredOperation::AcqGeq),
            8 => Some(SemaphoredOperation::AcqAnd),
            16 => Some(SemaphoredOperation::Reduction),
            _ => None,
        }
    }

    /// Extracts the semaphore release size from the Semaphored register.
    const fn semaphored_release_size(&self) -> SemaphoredReleaseSize {
        if (self.state.state().semaphore_d >> 24) & 1 == 0 {
            SemaphoredReleaseSize::SixteenBytes
        } else {
            SemaphoredReleaseSize::FourBytes
        }
    }

    /// Extracts the semaphore reduction operation from the Semaphored register.
    const fn semaphored_reduction(&self) -> SemaphoredReduction {
        match (self.state.state().semaphore_d >> 27) & 0xF {
            0 => SemaphoredReduction::Min,
            1 => SemaphoredReduction::Max,
            2 => SemaphoredReduction::Xor,
            3 => SemaphoredReduction::And,
            4 => SemaphoredReduction::Or,
            5 => SemaphoredReduction::Add,
            6 => SemaphoredReduction::Inc,
            7 => SemaphoredReduction::Dec,
            _ => SemaphoredReduction::Min,
        }
    }

    /// Extracts the semaphore format from the Semaphored register.
    const fn semaphored_format(&self) -> SemaphoredFormat {
        if (self.state.state().semaphore_d >> 31) & 1 == 0 {
            SemaphoredFormat::Signed
        } else {
            SemaphoredFormat::Unsigned
        }
    }

    /// Processes a semaphore operation using the current register state.
    fn semaphored(
        &self,
        memory: &MemoryManager,
        timestamp: u64,
        sem_mode: SemaphoreAcquireMode,
    ) -> SemaphoreOutcome {
        let address = self.semaphore_address();
        let mut value = self.state.state().semaphore_c as i32;
        let operation = self.semaphored_operation();
        let is_sixteen_bytes =
            self.semaphored_release_size() == SemaphoredReleaseSize::SixteenBytes;

        match operation {
            Some(SemaphoredOperation::Release) => {
                if let Some(syncpt_id) = try_decode_syncpt_shim(address) {
                    return SemaphoreOutcome::IncrementSyncpt(syncpt_id);
                }
                memory.mark_report_page(address);
                // SAFETY: Writing payload (and optional 16-byte timestamp) to GPU-mapped memory.
                unsafe {
                    if is_sixteen_bytes {
                        memory.write_val(address + 4, 0i32);
                        memory.write_val(address + 8, timestamp);
                    }
                    memory.write_val(address, value);
                }
            }
            Some(SemaphoredOperation::Reduction) => {
                if let Some(syncpt_id) = try_decode_syncpt_shim(address) {
                    return SemaphoreOutcome::IncrementSyncpt(syncpt_id);
                }
                memory.mark_report_page(address);
                let signed = self.semaphored_format() == SemaphoredFormat::Signed;
                // SAFETY: Reading the current semaphore value from GPU-mapped memory.
                let mem: i32 = unsafe { memory.read_val(address, false) };

                match self.semaphored_reduction() {
                    SemaphoredReduction::Min => {
                        value = if signed {
                            mem.min(value)
                        } else {
                            (mem as u32).min(value as u32) as i32
                        };
                    }
                    SemaphoredReduction::Max => {
                        value = if signed {
                            mem.max(value)
                        } else {
                            (mem as u32).max(value as u32) as i32
                        };
                    }
                    SemaphoredReduction::Xor => value ^= mem,
                    SemaphoredReduction::And => value &= mem,
                    SemaphoredReduction::Or => value |= mem,
                    SemaphoredReduction::Add => value = value.wrapping_add(mem),
                    SemaphoredReduction::Inc => {
                        value = if (mem as u32) < (value as u32) {
                            mem + 1
                        } else {
                            0
                        };
                    }
                    SemaphoredReduction::Dec => {
                        value = if (mem as u32) > 0 && (mem as u32) <= (value as u32) {
                            mem - 1
                        } else {
                            value
                        };
                    }
                }

                // SAFETY: Writing reduced value (and optional 16-byte timestamp) to GPU-mapped memory.
                unsafe {
                    if is_sixteen_bytes {
                        memory.write_val(address + 4, 0i32);
                        memory.write_val(address + 8, timestamp);
                    }
                    memory.write_val(address, value);
                }
            }
            Some(
                op @ (SemaphoredOperation::Acquire
                | SemaphoredOperation::AcqGeq
                | SemaphoredOperation::AcqAnd),
            ) => {
                let signed = self.semaphored_format() == SemaphoredFormat::Signed;
                if !memory.is_mapped(address) {
                    return SemaphoreOutcome::Done;
                }
                let wait = SemaphoreWait {
                    address,
                    payload: u64::from(value as u32),
                    is_64bit: false,
                    condition: match op {
                        SemaphoredOperation::AcqGeq if signed => {
                            AcquireCondition::CircularGreaterOrEqual
                        }
                        SemaphoredOperation::AcqGeq => AcquireCondition::GreaterOrEqual,
                        SemaphoredOperation::AcqAnd => AcquireCondition::And,
                        _ => AcquireCondition::Equal,
                    },
                };
                let check = || {
                    let mem = wait.read(memory, false);
                    (wait.accepts(mem), mem)
                };
                let (satisfied, mut last_mem) = check();
                if satisfied {
                    return SemaphoreOutcome::Done;
                }
                match sem_mode {
                    SemaphoreAcquireMode::Yield => return SemaphoreOutcome::Blocked(wait),
                    SemaphoreAcquireMode::ForceStep => {}
                    SemaphoreAcquireMode::BlockingWait => {
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_millis(50);
                        loop {
                            let (ok, mem) = check();
                            last_mem = mem;
                            if ok {
                                return SemaphoreOutcome::Done;
                            }
                            if std::time::Instant::now() >= deadline {
                                break;
                            }
                            std::thread::yield_now();
                        }
                    }
                }
                static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_TRACE").is_some()) {
                    eprintln!(
                        "[gpfifo-sem-timeout] legacy op={op:?} addr={address:#x} want={value:#x} got={last_mem:#x} signed={signed}"
                    );
                }
            }
            None => {}
        }
        SemaphoreOutcome::Done
    }

    /// Processes an Ampere `NVC76F_SEM_EXECUTE` (`0x6C`) semaphore operation.
    ///
    /// Uses `reserved_5c` (`SEM_ADDR_LO`), `reserved_60` (`SEM_ADDR_HI`),
    /// `reserved_64` (`SEM_PAYLOAD_LO`), `reserved_68` (`SEM_PAYLOAD_HI`), and
    /// `reserved_6c` (`SEM_EXECUTE`).
    fn ampere_sem_execute(
        &self,
        memory: &MemoryManager,
        timestamp: u64,
        sem_mode: SemaphoreAcquireMode,
    ) -> SemaphoreOutcome {
        let st = self.state.state();
        let addr_lo = u64::from(st.reserved_5c & 0xFFFF_FFFC);
        let addr_hi = u64::from(st.reserved_60 & 0x1_FFFF);
        let address = (addr_hi << 32) | addr_lo;
        let payload_lo = st.reserved_64;
        let payload_hi = st.reserved_68;
        let payload64 = (u64::from(payload_hi) << 32) | u64::from(payload_lo);
        let exec = st.reserved_6c;

        let op = exec & 0x7;
        let is_64bit = ((exec >> 24) & 1) != 0;
        let with_timestamp = ((exec >> 25) & 1) != 0;
        let red_op = (exec >> 27) & 0xF;
        let unsigned = ((exec >> 31) & 1) != 0;

        match op {
            // 1 = RELEASE
            1 => {
                if let Some(syncpt_id) = try_decode_syncpt_shim(address) {
                    return SemaphoreOutcome::IncrementSyncpt(syncpt_id);
                }
                if memory.is_mapped(address) {
                    memory.mark_report_page(address);
                    // SAFETY: Verified mapped GPU semaphore address.
                    unsafe {
                        if with_timestamp {
                            memory.write_val(address + 8, timestamp);
                        }
                        if is_64bit {
                            memory.write_val(address, payload64);
                        } else {
                            if with_timestamp {
                                memory.write_val(address + 4, 0u32);
                            }
                            memory.write_val(address, payload_lo);
                        }
                    }
                }
            }
            // 6 = REDUCTION
            6 => {
                if let Some(syncpt_id) = try_decode_syncpt_shim(address) {
                    return SemaphoreOutcome::IncrementSyncpt(syncpt_id);
                }
                if memory.is_mapped(address) {
                    memory.mark_report_page(address);
                    // SAFETY: Verified mapped GPU semaphore address.
                    unsafe {
                        if is_64bit {
                            let mem: u64 = memory.read_val(address, false);
                            let out = match red_op {
                                0 => {
                                    if unsigned {
                                        mem.min(payload64)
                                    } else {
                                        (mem as i64).min(payload64 as i64) as u64
                                    }
                                }
                                1 => {
                                    if unsigned {
                                        mem.max(payload64)
                                    } else {
                                        (mem as i64).max(payload64 as i64) as u64
                                    }
                                }
                                2 => mem ^ payload64,
                                3 => mem & payload64,
                                4 => mem | payload64,
                                5 => mem.wrapping_add(payload64),
                                6 => {
                                    if mem < payload64 {
                                        mem.wrapping_add(1)
                                    } else {
                                        0
                                    }
                                }
                                7 => {
                                    if mem > 0 && mem <= payload64 {
                                        mem.wrapping_sub(1)
                                    } else {
                                        payload64
                                    }
                                }
                                _ => payload64,
                            };
                            if with_timestamp {
                                memory.write_val(address + 8, timestamp);
                            }
                            memory.write_val(address, out);
                        } else {
                            let mem: u32 = memory.read_val(address, false);
                            let out = match red_op {
                                0 => {
                                    if unsigned {
                                        mem.min(payload_lo)
                                    } else {
                                        (mem as i32).min(payload_lo as i32) as u32
                                    }
                                }
                                1 => {
                                    if unsigned {
                                        mem.max(payload_lo)
                                    } else {
                                        (mem as i32).max(payload_lo as i32) as u32
                                    }
                                }
                                2 => mem ^ payload_lo,
                                3 => mem & payload_lo,
                                4 => mem | payload_lo,
                                5 => mem.wrapping_add(payload_lo),
                                6 => {
                                    if mem < payload_lo {
                                        mem.wrapping_add(1)
                                    } else {
                                        0
                                    }
                                }
                                7 => {
                                    if mem > 0 && mem <= payload_lo {
                                        mem.wrapping_sub(1)
                                    } else {
                                        payload_lo
                                    }
                                }
                                _ => payload_lo,
                            };
                            if with_timestamp {
                                memory.write_val(address + 4, 0u32);
                                memory.write_val(address + 8, timestamp);
                            }
                            memory.write_val(address, out);
                        }
                    }
                }
            }
            // 0 = ACQUIRE, 2 = ACQ_STRICT_GEQ, 3 = ACQ_CIRC_GEQ, 4 = ACQ_AND, 5 = ACQ_NOR
            0 | 2 | 3 | 4 | 5 => {
                if !memory.is_mapped(address) {
                    return SemaphoreOutcome::Done;
                }
                let wait = SemaphoreWait {
                    address,
                    payload: if is_64bit {
                        payload64
                    } else {
                        u64::from(payload_lo)
                    },
                    is_64bit,
                    condition: match op {
                        0 => AcquireCondition::Equal,
                        2 => AcquireCondition::GreaterOrEqual,
                        3 => AcquireCondition::CircularGreaterOrEqual,
                        4 => AcquireCondition::And,
                        _ => AcquireCondition::Nor,
                    },
                };
                let check = || {
                    let mem = wait.read(memory, false);
                    (wait.accepts(mem), mem)
                };
                let (satisfied, mut last_mem) = check();
                if satisfied {
                    return SemaphoreOutcome::Done;
                }
                match sem_mode {
                    SemaphoreAcquireMode::Yield => return SemaphoreOutcome::Blocked(wait),
                    SemaphoreAcquireMode::ForceStep => {}
                    SemaphoreAcquireMode::BlockingWait => {
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_millis(50);
                        loop {
                            let (ok, mem) = check();
                            last_mem = mem;
                            if ok {
                                return SemaphoreOutcome::Done;
                            }
                            if std::time::Instant::now() >= deadline {
                                break;
                            }
                            std::thread::yield_now();
                        }
                    }
                }
                static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_TRACE").is_some()) {
                    let want = wait.payload;
                    eprintln!(
                        "[gpfifo-sem-timeout] ampere op={op} is64={is_64bit} addr={address:#x} want={want:#x} got={last_mem:#x}"
                    );
                }
            }
            _ => {}
        }
        SemaphoreOutcome::Done
    }

    // ---------------------------------------------------------------
    // Syncpoint
    // ---------------------------------------------------------------

    /// Extracts the syncpoint operation from the Syncpointb register.
    const fn syncpointb_operation(&self) -> SyncpointbOperation {
        if self.state.state().syncpoint_b & 1 == 0 {
            SyncpointbOperation::Wait
        } else {
            SyncpointbOperation::Incr
        }
    }

    /// Extracts the syncpoint index from the Syncpointb register.
    const fn syncpointb_syncpt_index(&self) -> u32 {
        (self.state.state().syncpoint_b >> 8) & 0xFFF
    }

    /// Decodes the syncpoint register into an action.
    const fn decode_syncpointb(&self) -> SyncpointbAction {
        let operation = self.syncpointb_operation();
        let syncpt_id = self.syncpointb_syncpt_index();

        match operation {
            SyncpointbOperation::Wait => SyncpointbAction::Wait {
                id: syncpt_id,
                threshold: self.state.state().syncpoint_a,
            },
            SyncpointbOperation::Incr => SyncpointbAction::Increment { id: syncpt_id },
        }
    }

    // ---------------------------------------------------------------
    // MME Macro Management
    // ---------------------------------------------------------------

    /// Loads a word into the macro instruction RAM at the current pointer,
    /// then auto-increments the pointer.
    fn load_mme_instruction_ram(&mut self, data: i32) {
        self.macro_code_epoch += 1;
        if self.is_ampere {
            let word_ptr = self.mme2_write_word_ptr;
            if word_ptr < self.macro_code.len() {
                self.macro_code[word_ptr] = data;
            }
            self.mme2_write_word_ptr = word_ptr.wrapping_add(1);
            let loaded_insts = self.mme2_write_word_ptr / 3;
            if loaded_insts > self.diag_mme2_loaded_insts {
                self.diag_mme2_loaded_insts = loaded_insts;
            }
            self.state.state_mut().load_mme_instruction_ram_pointer = loaded_insts as u32;
            return;
        }
        let ptr = self.state.state().load_mme_instruction_ram_pointer as usize;
        if ptr < self.macro_code.len() {
            self.macro_code[ptr] = data;
        }
        let next = self
            .state
            .state()
            .load_mme_instruction_ram_pointer
            .wrapping_add(1);
        self.state.state_mut().load_mme_instruction_ram_pointer = next;
    }

    /// Stores a macro start address at the current pointer,
    /// then auto-increments the pointer.
    fn load_mme_start_address_ram(&mut self, argument: i32) {
        let ptr = self.state.state().load_mme_start_address_ram_pointer as usize;
        if ptr < self.macros.len() {
            self.macros[ptr] = Macro::new(argument);
            if ptr < MACROS_COUNT {
                self.fast_sub0_hle[ptr] = MacroHleFunctionName::None;
                let mask = !(1u128 << ptr);
                self.pending_macros &= mask;
                self.queued_args_macros &= mask;
                self.non_hle_sub0 &= mask;
            }
        }
        let next = self
            .state
            .state()
            .load_mme_start_address_ram_pointer
            .wrapping_add(1);
        self.state.state_mut().load_mme_start_address_ram_pointer = next;
    }

    /// Pushes an argument to a macro's execution engine FIFO.
    pub fn mme_push_argument(&mut self, index: usize, gpu_va: u64, argument: i32) {
        if let Some(m) = self.macros.get_mut(index) {
            m.push_argument(gpu_va, argument);
            if index < MACROS_COUNT {
                self.queued_args_macros |= 1u128 << index;
                if self.is_ampere && diag_mme_enabled() {
                    self.diag_mme2_args[index] += 1;
                }
            }
        }
    }

    /// Pushes consecutive command buffer words, the first one located at
    /// `gpu_va`, to a macro's execution engine FIFO.
    pub fn mme_push_arguments(&mut self, index: usize, gpu_va: u64, arguments: &[i32]) {
        if let Some(m) = self.macros.get_mut(index) {
            m.push_arguments(gpu_va, arguments);
            if index < MACROS_COUNT {
                if !arguments.is_empty() {
                    self.queued_args_macros |= 1u128 << index;
                }
                if self.is_ampere && diag_mme_enabled() {
                    self.diag_mme2_args[index] += arguments.len() as u64;
                }
            }
        }
    }

    /// Drains the arguments queued for a macro.
    #[cfg(test)]
    pub fn take_macro_arguments(&mut self, index: usize) -> Vec<crate::engine::mme::FifoWord> {
        if index < MACROS_COUNT {
            self.queued_args_macros &= !(1u128 << index);
        }
        self.macros[index].take_arguments()
    }

    /// Peeks a macro's `SkipFlush` hint before the next GPFIFO entry carrying
    /// its arguments is read (needed for Ampere `SetComputeIndirectGrid` where
    /// `arg0` itself lives inside a 12-byte GPU-written indirect buffer).
    pub fn peek_macro_skip_flush(
        &mut self,
        index: usize,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
    ) -> MacroStartResult {
        if let Some(m) = self.macros.get_mut(index) {
            m.peek_skip_flush_with_arch(
                capabilities,
                enable_macro_hle,
                self.is_ampere,
                &self.macro_code,
            )
        } else {
            MacroStartResult::None
        }
    }

    /// Prepares a macro for execution.
    pub fn mme_start(
        &mut self,
        index: usize,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
        argument: i32,
    ) -> MacroStartResult {
        self.mme_start_with_va(index, capabilities, enable_macro_hle, u64::MAX, argument)
    }

    /// Like [`Self::mme_start`], also recording `gpu_va` of the first argument.
    pub fn mme_start_with_va(
        &mut self,
        index: usize,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
        gpu_va: u64,
        argument: i32,
    ) -> MacroStartResult {
        if let Some(m) = self.macros.get_mut(index) {
            if index < MACROS_COUNT {
                self.pending_macros |= 1u128 << index;
            }
            m.start_execution_with_arch_va(
                capabilities,
                enable_macro_hle,
                self.is_ampere,
                &self.macro_code,
                gpu_va,
                argument,
            )
        } else {
            MacroStartResult::None
        }
    }

    /// Returns `true` if `index` is the Ampere NVN2 compute indirect-UBO
    /// uploader macro (`slot=0x3d`, 11 insts = 132 bytes) that writes
    /// `DRAM[0x20..=0x22]` (`grid_x, grid_y, grid_z`) to `OFFSET_OUT + 4`.
    #[must_use]
    pub fn is_ampere_compute_indirect_ubo_macro(&self, index: usize) -> bool {
        if !self.is_ampere {
            return false;
        }
        let Some(m) = self.macros.get(index) else {
            return false;
        };
        const EXPECTED: Hash128 = Hash128::new(0x73c7_d080_3d3d_eb89, 0x8f61_eaca_9025_bc73);
        const LEN_WORDS: usize = 33; // 11 insts * 3 words = 132 bytes
        let w_start = m.position().saturating_mul(3);
        let Some(slice) = self.macro_code.get(w_start..w_start + LEN_WORDS) else {
            return false;
        };
        Hash128::compute(words_as_bytes(slice)) == EXPECTED
    }

    /// Returns whether macro slot `index` is matched to an HLE implementation.
    #[inline]
    #[must_use]
    pub fn is_macro_hle(&self, index: usize) -> bool {
        self.macros.get(index).is_some_and(Macro::is_hle)
    }

    /// Executes a pending macro via the MME interpreter (Maxwell `MMEv1` or Ampere `MMEv2`).
    pub fn call_mme<S: Mme2Target>(&mut self, index: usize, state: &mut S) {
        self.call_mme_with_context(index, state, None, None);
    }

    /// Executes a prepared non-HLE macro directly from a self-contained
    /// subchannel-0 packet `(arg0_va, arg0, rest_va, rest_args)` without
    /// breaking the subchannel-0 burst.
    #[allow(clippy::too_many_arguments)]
    pub fn call_mme_inline_slice<S: Mme2Target>(
        &mut self,
        index: usize,
        capabilities: &Capabilities,
        arg0_va: u64,
        arg0: i32,
        rest_va: u64,
        rest_args: &[i32],
        state: &mut S,
        memory: Option<&MemoryManager>,
        sync: Option<&SynchronizationManager>,
    ) {
        if let Some(m) = self.macros.get_mut(index) {
            if index < MACROS_COUNT {
                self.pending_macros |= 1u128 << index;
            }
            // Slot is already prepared (`non_hle_sub0` is set), so `prepare()`
            // returns immediately and only `arg0`/`arg0_va` are latched.
            let _ = m.start_execution_with_arch_va(
                capabilities,
                true,
                self.is_ampere,
                &self.macro_code,
                arg0_va,
                arg0,
            );
        }
        self.call_mme_slice_with_context(index, rest_va, rest_args, state, memory, sync);
    }

    /// Like [`Self::call_mme_with_context`], consuming trailing command-buffer
    /// arguments directly from `rest_args` without materializing `FifoWord`
    /// entries when no leftover FIFO arguments are queued.
    #[allow(clippy::too_many_arguments)]
    pub fn call_mme_slice_with_context<S: Mme2Target>(
        &mut self,
        index: usize,
        rest_va: u64,
        rest_args: &[i32],
        state: &mut S,
        memory: Option<&MemoryManager>,
        sync: Option<&SynchronizationManager>,
    ) {
        let was_pending = index < MACROS_COUNT && (self.pending_macros & (1u128 << index)) != 0;
        if index < MACROS_COUNT {
            self.pending_macros &= !(1u128 << index);
        }
        if let Some(m) = self.macros.get_mut(index) {
            if self.is_ampere {
                let diag = diag_mme_enabled();
                if diag && index < MACROS_COUNT {
                    self.diag_mme2_args[index] += rest_args.len() as u64;
                }
                let t0 = diag.then(std::time::Instant::now);
                m.execute_mme2_slice(
                    &self.macro_code,
                    self.macro_code_epoch,
                    rest_va,
                    rest_args,
                    &mut self.mme2_shared,
                    state,
                    memory,
                    sync,
                );
                if let Some(t0) = t0 {
                    let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0);
                    MME2_DIAG_INTERP_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if index < MACROS_COUNT {
                        self.diag_mme2_calls[index] += 1;
                        self.diag_mme2_ns[index] += elapsed_ns;
                        MME2_DIAG_INTERP_SLOTS[index]
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    if elapsed_ns > 50_000_000 {
                        static SLOW_MME2_CNT: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        if SLOW_MME2_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                            let pos = m.position();
                            let w_start = pos.saturating_mul(3).min(self.macro_code.len());
                            let w_end = (w_start + 36).min(self.macro_code.len());
                            let words: Vec<String> = self.macro_code[w_start..w_end]
                                .iter()
                                .map(|w| format!("{:#010x}", *w as u32))
                                .collect();
                            eprintln!(
                                "[diag-mme2-slow] slot={index:#04x} pos={pos} ms={:.1} w0..=[{}]",
                                elapsed_ns as f64 / 1e6,
                                words.join(","),
                            );
                        }
                    }
                }
            } else if diag_mme_enabled() {
                let mut target = TimedTarget {
                    target: state,
                    engine_ns: 0,
                };
                let start = std::time::Instant::now();
                m.execute_typed_slice(
                    &self.macro_code,
                    self.macro_code_epoch,
                    rest_va,
                    rest_args,
                    &mut target,
                );
                let total_ns = elapsed_ns(start);
                let stats = &mut self.diag_mme1[index];
                stats.calls += 1;
                stats.total_ns += total_ns;
                stats.exclusive_ns += total_ns.saturating_sub(target.engine_ns);
            } else {
                m.execute_typed_slice(
                    &self.macro_code,
                    self.macro_code_epoch,
                    rest_va,
                    rest_args,
                    state,
                );
            }
            if index < MACROS_COUNT {
                let bit = 1u128 << index;
                if m.has_queued_arguments() {
                    self.queued_args_macros |= bit;
                } else {
                    self.queued_args_macros &= !bit;
                }
                if was_pending && !m.is_hle() {
                    self.non_hle_sub0 |= bit;
                }
            }
        }
    }

    /// Executes a pending macro with optional GPU memory and syncpoint access
    /// (needed for Ampere `MMEv2` DMA reads/writes and syncpoint shim writes).
    pub fn call_mme_with_context<S: Mme2Target>(
        &mut self,
        index: usize,
        state: &mut S,
        memory: Option<&MemoryManager>,
        sync: Option<&SynchronizationManager>,
    ) {
        let was_pending = index < MACROS_COUNT && (self.pending_macros & (1u128 << index)) != 0;
        if index < MACROS_COUNT {
            self.pending_macros &= !(1u128 << index);
        }
        if let Some(m) = self.macros.get_mut(index) {
            if self.is_ampere {
                let t0 = diag_mme_enabled().then(std::time::Instant::now);
                m.execute_mme2(
                    &self.macro_code,
                    self.macro_code_epoch,
                    &mut self.mme2_shared,
                    state,
                    memory,
                    sync,
                );
                if let Some(t0) = t0 {
                    let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0);
                    MME2_DIAG_INTERP_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if index < MACROS_COUNT {
                        self.diag_mme2_calls[index] += 1;
                        self.diag_mme2_ns[index] += elapsed_ns;
                        MME2_DIAG_INTERP_SLOTS[index]
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    if elapsed_ns > 50_000_000 {
                        static SLOW_MME2_CNT: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        if SLOW_MME2_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                            let pos = m.position();
                            let w_start = pos.saturating_mul(3).min(self.macro_code.len());
                            let w_end = (w_start + 36).min(self.macro_code.len());
                            let words: Vec<String> = self.macro_code[w_start..w_end]
                                .iter()
                                .map(|w| format!("{:#010x}", *w as u32))
                                .collect();
                            eprintln!(
                                "[diag-mme2-slow] slot={index:#04x} pos={pos} ms={:.1} w0..=[{}]",
                                elapsed_ns as f64 / 1e6,
                                words.join(","),
                            );
                        }
                    }
                }
            } else if diag_mme_enabled() {
                let mut target = TimedTarget {
                    target: state,
                    engine_ns: 0,
                };
                let start = std::time::Instant::now();
                m.execute_typed(&self.macro_code, self.macro_code_epoch, &mut target);
                let total_ns = elapsed_ns(start);
                let stats = &mut self.diag_mme1[index];
                stats.calls += 1;
                stats.total_ns += total_ns;
                stats.exclusive_ns += total_ns.saturating_sub(target.engine_ns);
            } else {
                m.execute_typed(&self.macro_code, self.macro_code_epoch, state);
            }
            if index < MACROS_COUNT {
                let bit = 1u128 << index;
                if m.has_queued_arguments() {
                    self.queued_args_macros |= bit;
                } else {
                    self.queued_args_macros &= !bit;
                }
                if was_pending && !m.is_hle() {
                    self.non_hle_sub0 |= bit;
                }
            }
        }
    }

    /// The `count` slots of `MMEv1` macros without an HLE implementation that took the most
    /// time of their own.
    fn hottest_mme1_slots(&self, count: usize) -> Vec<(usize, Mme1SlotStats)> {
        let mut slots: Vec<(usize, Mme1SlotStats)> = self
            .diag_mme1
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, stats)| stats.calls != 0)
            .collect();
        slots.sort_by_key(|(_, stats)| std::cmp::Reverse(stats.exclusive_ns));
        slots.truncate(count);
        slots
    }

    /// Logs the hottest `MMEv1` macros without an HLE implementation, with what it takes to
    /// add them to the HLE table. `RYUJINX_DIAG_MME1_DUMP` adds the code.
    fn log_mme1_stats(&self) {
        let sum = |field: fn(&Mme1SlotStats) -> u64| self.diag_mme1.iter().map(field).sum::<u64>();
        let calls = sum(|stats| stats.calls);
        if calls == 0 {
            return;
        }
        let ms = |ns: u64| ns as f64 / 1e6;
        eprintln!(
            "[diag-mme1] total_calls={calls} total={:.1}ms exclusive={:.1}ms",
            ms(sum(|stats| stats.total_ns)),
            ms(sum(|stats| stats.exclusive_ns)),
        );
        let has_dump = std::env::var_os("RYUJINX_DIAG_MME1_DUMP").is_some();
        for (slot, stats) in self.hottest_mme1_slots(12) {
            let code = self.mme1_code(slot);
            let hash = Hash128::compute(words_as_bytes(code));
            eprintln!(
                "[diag-mme1]   slot={slot:#04x} calls={} exclusive_ms={:.1} total_ms={:.1} len_bytes={:#x} hash=({:#018x},{:#018x})",
                stats.calls,
                ms(stats.exclusive_ns),
                ms(stats.total_ns),
                size_of_val(code),
                hash.low,
                hash.high,
            );
            if has_dump {
                eprintln!("[diag-mme1-code] slot={slot:#04x} words={code:#010x?}");
            }
        }
    }

    /// Code of an `MMEv1` macro, up to the last instruction that can run.
    fn mme1_code(&self, slot: usize) -> &[i32] {
        let slot = &self.macros[slot];
        let code = self.macro_code.get(slot.position()..).unwrap_or_default();
        // Without a known end, the first words have to do.
        let len = slot.mme1_code_len().unwrap_or(64);
        &code[..len.min(code.len())]
    }

    /// Clears the pending bit for `index` after an HLE execution and caches
    /// `func` when it is eligible for inline subchannel-0 burst fusion.
    #[inline]
    fn note_hle_executed(&mut self, index: usize, func: MacroHleFunctionName) {
        if index < MACROS_COUNT {
            let bit = 1u128 << index;
            self.pending_macros &= !bit;
            self.non_hle_sub0 &= !bit;
            if self.macros[index].has_queued_arguments() {
                self.queued_args_macros |= bit;
            } else {
                self.queued_args_macros &= !bit;
            }
            if is_fast_sub0_hle(func) {
                self.fast_sub0_hle[index] = func;
            }
        }
    }

    /// Returns the cached fast subchannel-0 HLE function for macro slot
    /// `index` when it is loaded and matched, has no queued FIFO arguments,
    /// and has no pending execution.
    #[inline]
    #[must_use]
    pub const fn try_peek_fast_sub0_hle(&self, index: usize) -> Option<MacroHleFunctionName> {
        if index >= MACROS_COUNT {
            return None;
        }
        let func = self.fast_sub0_hle[index];
        let blocked = self.pending_macros | self.queued_args_macros;
        if matches!(func, MacroHleFunctionName::None)
            || (blocked != 0 && (blocked & (1u128 << index)) != 0)
        {
            return None;
        }
        Some(func)
    }

    /// Returns a snapshot of `(fast_sub0_hle, pending_macros | queued_args_macros)`
    /// so `ThreeDClass`'s subchannel-0 burst loop can hoist macro dispatch
    /// lookups into registers/stack across consecutive packets.
    #[inline]
    #[must_use]
    pub(crate) const fn fast_sub0_hle_snapshot(
        &self,
    ) -> ([MacroHleFunctionName; MACROS_COUNT], u128) {
        (
            self.fast_sub0_hle,
            self.pending_macros | self.queued_args_macros,
        )
    }

    /// Returns `true` when macro slot `index` has already been prepared as a
    /// non-HLE macro, has no queued FIFO arguments, and has no pending
    /// execution, so a self-contained subchannel-0 packet can run inline.
    #[inline]
    #[must_use]
    pub const fn is_inline_non_hle_sub0(&self, index: usize) -> bool {
        if index >= MACROS_COUNT {
            return false;
        }
        let bit = 1u128 << index;
        (self.non_hle_sub0 & bit) != 0
            && ((self.pending_macros | self.queued_args_macros) & bit) == 0
    }

    /// Returns `true` when macro slot `index` has a pending execution started
    /// via [`Self::mme_start_with_va`].
    #[inline]
    #[must_use]
    pub(crate) const fn is_macro_pending(&self, index: usize) -> bool {
        index < MACROS_COUNT && (self.pending_macros & (1u128 << index)) != 0
    }

    /// Returns `true` when macro slot `index` has a pending execution started
    /// via [`Self::mme_start_with_va`] that matches a cached fast subchannel-0
    /// HLE macro and has no queued FIFO arguments, so Entry N+1 can execute it
    /// directly via `macro_hle::try_execute_inline_sub0_hle`.
    #[inline]
    #[must_use]
    pub const fn is_pending_fast_sub0_hle(&self, index: usize) -> bool {
        if index >= MACROS_COUNT {
            return false;
        }
        let bit = 1u128 << index;
        (self.pending_macros & bit) != 0
            && (self.queued_args_macros & bit) == 0
            && !matches!(self.fast_sub0_hle[index], MacroHleFunctionName::None)
    }

    /// Records diagnostic counters for an inline Tier 0/1/2 subchannel-0 HLE
    /// execution (matching [`Self::execute_pending_hle_slice_with_mme2`]).
    #[inline]
    pub fn record_inline_hle_diag(&mut self, index: usize, rest_args_len: usize) {
        self.record_inline_hle_diag_weighted(index, 1, rest_args_len);
    }

    /// Weighted variant of [`Self::record_inline_hle_diag`] for 1-in-N sampled
    /// diagnostics.
    #[inline]
    pub(crate) fn record_inline_hle_diag_weighted(
        &mut self,
        index: usize,
        count: u64,
        rest_args_len: usize,
    ) {
        if self.is_ampere && diag_mme_enabled() {
            self.diag_mme2_hle_calls += count;
            MME2_DIAG_HLE_CALLS.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
            if index < MACROS_COUNT {
                self.diag_mme2_args[index] += (rest_args_len as u64).saturating_mul(count);
            }
        }
    }

    /// If slot `index` has a pending matched HLE macro, invokes `f` with its
    /// `(function, arg0, &mut fifo)` in place (zero FIFO reallocation) and
    /// returns `true`.
    pub fn execute_pending_hle<F>(&mut self, index: usize, f: F) -> bool
    where
        F: FnOnce(
            MacroHleFunctionName,
            i32,
            &mut std::collections::VecDeque<crate::engine::mme::FifoWord>,
        ),
    {
        self.execute_pending_hle_with_va(index, |func, arg0, _va, fifo| f(func, arg0, fifo))
    }

    /// Like [`Self::execute_pending_hle`], also supplying `arg0`'s GPU VA.
    pub fn execute_pending_hle_with_va<F>(&mut self, index: usize, f: F) -> bool
    where
        F: FnOnce(
            MacroHleFunctionName,
            i32,
            u64,
            &mut std::collections::VecDeque<crate::engine::mme::FifoWord>,
        ),
    {
        let mut matched_func = MacroHleFunctionName::None;
        let handled = self.macros.get_mut(index).is_some_and(|m| {
            m.execute_pending_hle_with_va(|func, arg0, va, fifo| {
                matched_func = func;
                f(func, arg0, va, fifo);
            })
        });
        if handled {
            self.note_hle_executed(index, matched_func);
        }
        handled
    }

    /// Like [`Self::execute_pending_hle_with_va`], also borrowing the channel's
    /// persistent [`Mme2SharedState`] in place for native Ampere `MMEv2` HLEs.
    pub fn execute_pending_hle_with_mme2<F>(&mut self, index: usize, f: F) -> bool
    where
        F: FnOnce(
            MacroHleFunctionName,
            i32,
            u64,
            &mut std::collections::VecDeque<crate::engine::mme::FifoWord>,
            &mut Mme2SharedState,
        ),
    {
        let shared = &mut self.mme2_shared;
        let is_ampere = self.is_ampere;
        let mut matched_func = MacroHleFunctionName::None;
        let handled = self.macros.get_mut(index).is_some_and(|m| {
            m.execute_pending_hle_with_va(|func, arg0, va, fifo| {
                matched_func = func;
                f(func, arg0, va, fifo, shared);
            })
        });
        if handled {
            self.note_hle_executed(index, matched_func);
            if is_ampere && diag_mme_enabled() {
                self.diag_mme2_hle_calls += 1;
                MME2_DIAG_HLE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        handled
    }

    /// Like [`Self::execute_pending_hle_with_mme2`], supplying trailing
    /// command-buffer words directly as a zero-copy
    /// [`MacroArgs`](crate::engine::mme::macro_hle::MacroArgs) stream when no
    /// leftover arguments are queued.
    #[inline]
    pub fn execute_pending_hle_slice_with_mme2<F>(
        &mut self,
        index: usize,
        rest_va: u64,
        rest_args: &[i32],
        f: F,
    ) -> bool
    where
        F: FnOnce(
            MacroHleFunctionName,
            i32,
            u64,
            &mut crate::engine::mme::macro_hle::MacroArgs<'_>,
            &mut Mme2SharedState,
        ),
    {
        let shared = &mut self.mme2_shared;
        let is_ampere = self.is_ampere;
        let mut matched_func = MacroHleFunctionName::None;
        let handled = self.macros.get_mut(index).is_some_and(|m| {
            m.execute_pending_hle_slice_with_va(rest_va, rest_args, |func, arg0, va, args| {
                matched_func = func;
                f(func, arg0, va, args, shared);
            })
        });
        if handled {
            self.note_hle_executed(index, matched_func);
            if is_ampere && diag_mme_enabled() {
                self.diag_mme2_hle_calls += 1;
                MME2_DIAG_HLE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if index < MACROS_COUNT {
                    self.diag_mme2_args[index] += rest_args.len() as u64;
                }
            }
        }
        handled
    }

    /// A macro slot's start position and the first `words` code words at it
    /// (bring-up diagnostics: shows whether macro RAM holds sane code).
    #[must_use]
    pub fn macro_snapshot(&self, index: usize, words: usize) -> Option<(usize, Vec<i32>)> {
        let position = self.macros.get(index)?.position();
        let word_start = if self.is_ampere {
            position.saturating_mul(3)
        } else {
            position
        };
        let end = (word_start + words).min(self.macro_code.len());
        Some((position, self.macro_code.get(word_start..end)?.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::PteKind;
    use crate::memory::memory_manager::PhysicalMemoryOps;
    use parking_lot::Mutex;

    /// Physical memory mock with actual backing storage.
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
            let start = pa as usize;
            let end = start + data.len();
            if end <= mem.len() {
                data.copy_from_slice(&mem[start..end]);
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
            let start = pa as usize;
            let end = start + data.len();
            if end <= mem.len() {
                mem[start..end].copy_from_slice(data);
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

    /// Creates a `MemoryManager` with backing storage and an identity mapping.
    fn make_test_memory() -> MemoryManager {
        let phys = Box::new(TestPhysicalMem::new(0x10000));
        let mm = MemoryManager::new(phys);
        // Map GPU VA 0x1000..0x11000 -> PA 0x0000..0x10000
        mm.map(0, 0x1000, 0x10000, PteKind::Pitch);
        mm
    }

    /// Reads an i32 from GPU VA in the test memory.
    fn read_i32(mm: &MemoryManager, va: u64) -> i32 {
        unsafe { mm.read_val::<i32>(va, false) }
    }

    /// Writes an i32 to GPU VA in the test memory.
    fn write_i32(mm: &MemoryManager, va: u64, value: i32) {
        unsafe { mm.write_val::<i32>(va, value) }
    }

    // ---------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------

    #[test]
    fn new_class_has_empty_macros() {
        let cls = GPFifoClass::new();
        assert_eq!(cls.macros.len(), MACROS_COUNT);
        assert_eq!(cls.macro_code.len(), MACRO_CODE_SIZE);
        assert!(!cls.is_sync_pending());
    }

    // ---------------------------------------------------------------
    // Bitfield accessors
    // ---------------------------------------------------------------

    #[test]
    fn semaphore_address_extraction() {
        let mut cls = GPFifoClass::new();
        // Semaphore A at offset 0x10: upper 8 bits of address
        cls.state.write(0x10, 0x42);
        // Semaphore B at offset 0x14: lower bits (4-byte aligned)
        cls.state.write(0x14, 0x1000_i32);
        assert_eq!(cls.semaphore_address(), (0x42_u64 << 32) | 0x1000);
    }

    #[test]
    fn semaphored_operation_extraction() {
        let mut cls = GPFifoClass::new();
        // Semaphored at offset 0x1C
        cls.state.write(0x1C, SemaphoredOperation::Release as i32);
        assert_eq!(
            cls.semaphored_operation(),
            Some(SemaphoredOperation::Release)
        );

        cls.state.write(0x1C, SemaphoredOperation::Reduction as i32);
        assert_eq!(
            cls.semaphored_operation(),
            Some(SemaphoredOperation::Reduction)
        );
    }

    #[test]
    fn semaphored_release_size_extraction() {
        let mut cls = GPFifoClass::new();
        // bit[24] = 0 => SixteenBytes
        cls.state.write(0x1C, 0);
        assert_eq!(
            cls.semaphored_release_size(),
            SemaphoredReleaseSize::SixteenBytes
        );
        // bit[24] = 1 => FourBytes
        cls.state.write(0x1C, 1 << 24);
        assert_eq!(
            cls.semaphored_release_size(),
            SemaphoredReleaseSize::FourBytes
        );
    }

    #[test]
    fn semaphored_reduction_extraction() {
        let mut cls = GPFifoClass::new();
        // bits[30:27] = 5 => Add
        cls.state.write(0x1C, 5 << 27);
        assert_eq!(cls.semaphored_reduction(), SemaphoredReduction::Add);
    }

    #[test]
    fn syncpointb_extraction() {
        let mut cls = GPFifoClass::new();
        // Syncpoint A (payload) at 0x70
        cls.state.write(0x70, 100);
        // Syncpoint B at 0x74: bit[0]=1 (Incr), bits[19:8]=42 (syncpt_index)
        cls.state.write(0x74, 1 | (42 << 8));
        assert_eq!(cls.syncpointb_operation(), SyncpointbOperation::Incr);
        assert_eq!(cls.syncpointb_syncpt_index(), 42);
    }

    // ---------------------------------------------------------------
    // Semaphore operations
    // ---------------------------------------------------------------

    #[test]
    fn semaphore_release_writes_payload() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        // Set semaphore address = 0x2000 (mapped via 0x1000 base)
        cls.state.write(0x10, 0); // upper = 0
        cls.state.write(0x14, 0x2000_i32); // lower = 0x2000

        // Set payload = 0xDEAD
        cls.state.write(0x18, 0xDEAD_i32);

        // Set operation = Release (2), release_size = FourBytes (bit 24)
        cls.state.write(0x1C, 2 | (1 << 24));

        cls.semaphored(&mm, 0, SemaphoreAcquireMode::BlockingWait);

        assert_eq!(read_i32(&mm, 0x2000), 0xDEAD);
    }

    #[test]
    fn semaphore_release_sixteen_bytes_writes_timestamp() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 42);
        // Release (2), SixteenBytes (bit 24 = 0)
        cls.state.write(0x1C, 2);

        cls.semaphored(
            &mm,
            0x1234_5678_9ABC_DEF0,
            SemaphoreAcquireMode::BlockingWait,
        );

        // Payload at address
        assert_eq!(read_i32(&mm, 0x2000), 42);
        // Zero at address + 4
        assert_eq!(read_i32(&mm, 0x2004), 0);
        // Timestamp at address + 8
        let ts_lo = read_i32(&mm, 0x2008) as u32;
        let ts_hi = read_i32(&mm, 0x200C) as u32;
        let ts = u64::from(ts_lo) | (u64::from(ts_hi) << 32);
        assert_eq!(ts, 0x1234_5678_9ABC_DEF0);
    }

    #[test]
    fn semaphore_reduction_add() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        // Write initial value 10 at 0x2000
        write_i32(&mm, 0x2000, 10);

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 5); // payload = 5
        // Reduction (16), FourBytes (1<<24), Reduction=Add (5<<27)
        cls.state.write(0x1C, 16 | (1 << 24) | (5 << 27));

        cls.semaphored(&mm, 0, SemaphoreAcquireMode::BlockingWait);

        // 10 + 5 = 15
        assert_eq!(read_i32(&mm, 0x2000), 15);
    }

    #[test]
    fn semaphore_reduction_min_signed() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        write_i32(&mm, 0x2000, 20);

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 5); // payload = 5
        // Reduction (16), FourBytes (1<<24), Reduction=Min (0<<27), Format=Signed (0<<31)
        cls.state.write(0x1C, 16 | (1 << 24));

        cls.semaphored(&mm, 0, SemaphoreAcquireMode::BlockingWait);

        assert_eq!(read_i32(&mm, 0x2000), 5);
    }

    #[test]
    fn semaphore_reduction_max_unsigned() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        write_i32(&mm, 0x2000, -1); // 0xFFFFFFFF unsigned max

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 5); // payload = 5
        // Reduction (16), FourBytes (1<<24), Reduction=Max (1<<27), Format=Unsigned (1<<31)
        let unsigned_bit: i32 = (1u32 << 31) as i32;
        cls.state
            .write(0x1C, 16 | (1 << 24) | (1 << 27) | unsigned_bit);

        cls.semaphored(&mm, 0, SemaphoreAcquireMode::BlockingWait);

        // max(0xFFFFFFFF, 5) unsigned = 0xFFFFFFFF
        assert_eq!(read_i32(&mm, 0x2000), -1);
    }

    #[test]
    fn semaphore_reduction_xor() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        write_i32(&mm, 0x2000, 0xFF);

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 0x0F); // payload
        // Reduction (16), FourBytes (1<<24), Reduction=Xor (2<<27)
        cls.state.write(0x1C, 16 | (1 << 24) | (2 << 27));

        cls.semaphored(&mm, 0, SemaphoreAcquireMode::BlockingWait);

        assert_eq!(read_i32(&mm, 0x2000), 0xFF ^ 0x0F);
    }

    #[test]
    fn semaphore_reduction_inc() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        // mem=3, value=10 => (3 < 10) => result = 3+1 = 4
        write_i32(&mm, 0x2000, 3);

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 10);
        // Reduction (16), FourBytes (1<<24), Reduction=Inc (6<<27)
        cls.state.write(0x1C, 16 | (1 << 24) | (6 << 27));

        cls.semaphored(&mm, 0, SemaphoreAcquireMode::BlockingWait);

        assert_eq!(read_i32(&mm, 0x2000), 4);
    }

    #[test]
    fn semaphore_reduction_dec() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        // mem=5, value=10 => (5 > 0 && 5 <= 10) => result = 5-1 = 4
        write_i32(&mm, 0x2000, 5);

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 10);
        // Reduction (16), FourBytes (1<<24), Reduction=Dec (7<<27)
        cls.state.write(0x1C, 16 | (1 << 24) | (7 << 27));

        cls.semaphored(&mm, 0, SemaphoreAcquireMode::BlockingWait);

        assert_eq!(read_i32(&mm, 0x2000), 4);
    }

    // ---------------------------------------------------------------
    // Syncpoint action
    // ---------------------------------------------------------------

    #[test]
    fn syncpointb_wait_action() {
        let mut cls = GPFifoClass::new();
        cls.state.write(0x70, 500); // payload (threshold)
        cls.state.write(0x74, 7 << 8); // Wait, syncpt_index=7

        let action = cls.decode_syncpointb();
        assert_eq!(
            action,
            SyncpointbAction::Wait {
                id: 7,
                threshold: 500
            }
        );
    }

    #[test]
    fn syncpointb_increment_action() {
        let mut cls = GPFifoClass::new();
        cls.state.write(0x74, 1 | (3 << 8)); // Incr, syncpt_index=3

        let action = cls.decode_syncpointb();
        assert_eq!(action, SyncpointbAction::Increment { id: 3 });
    }

    // ---------------------------------------------------------------
    // Write dispatch
    // ---------------------------------------------------------------

    #[test]
    fn write_semaphored_returns_action() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        // Set up address + release
        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 99);

        let action = cls.write(0x1C, 2 | (1 << 24), Some(&mm), 0);
        assert_eq!(action, FifoRegisterAction::Semaphored);
        assert_eq!(read_i32(&mm, 0x2000), 99);
    }

    #[test]
    fn write_wait_for_idle_sets_pending() {
        let mut cls = GPFifoClass::new();
        let action = cls.write(0x110, 0, None, 0);
        assert_eq!(action, FifoRegisterAction::WaitForIdle);
        assert!(cls.is_sync_pending());

        // Clear it
        assert!(cls.create_pending_syncs());
        assert!(!cls.is_sync_pending());
    }

    #[test]
    fn write_set_reference_returns_action() {
        let mut cls = GPFifoClass::new();
        let action = cls.write(0x50, 0, None, 0);
        assert_eq!(action, FifoRegisterAction::SetReference);
    }

    #[test]
    fn write_syncpointb_returns_action() {
        let mut cls = GPFifoClass::new();
        cls.state.write(0x70, 200); // threshold
        let action = cls.write(0x74, 5 << 8, None, 0); // Wait, id=5
        assert_eq!(
            action,
            FifoRegisterAction::Syncpointb(SyncpointbAction::Wait {
                id: 5,
                threshold: 200
            })
        );
    }

    #[test]
    fn write_shadow_ram_control_returns_value() {
        let mut cls = GPFifoClass::new();
        let action = cls.write(0x124, 2, None, 0);
        assert_eq!(action, FifoRegisterAction::SetMmeShadowRamControl(2));
    }

    // ---------------------------------------------------------------
    // MME Macro loading
    // ---------------------------------------------------------------

    #[test]
    fn load_mme_instruction_ram_auto_increments() {
        let mut cls = GPFifoClass::new();
        // Set pointer to 0
        cls.state.write(0x114, 0);
        // Load two instructions
        cls.write(0x118, 0x1111, None, 0);
        cls.write(0x118, 0x2222, None, 0);

        assert_eq!(cls.macro_code[0], 0x1111);
        assert_eq!(cls.macro_code[1], 0x2222);
        // Pointer should be at 2
        assert_eq!(cls.state.state().load_mme_instruction_ram_pointer, 2);
    }

    #[test]
    fn load_mme_start_address_ram_creates_macros() {
        let mut cls = GPFifoClass::new();
        // Set pointer to 0
        cls.state.write(0x11C, 0);
        // Load start address = 100 for macro 0
        cls.write(0x120, 100, None, 0);
        // Load start address = 200 for macro 1
        cls.write(0x120, 200, None, 0);

        assert_eq!(cls.macros[0].position(), 100);
        assert_eq!(cls.macros[1].position(), 200);
        assert_eq!(cls.state.state().load_mme_start_address_ram_pointer, 2);
    }

    // ---------------------------------------------------------------
    // MME Macro execution
    // ---------------------------------------------------------------

    #[test]
    fn mme_start_and_call() {
        let mut cls = GPFifoClass::new();

        // Load a simple 3-word program at position 0
        cls.macro_code[0] = 0x0000_0090_i32; // NOP-like
        cls.macro_code[1] = 0x0000_0090_i32;
        cls.macro_code[2] = 0x0000_0090_i32;

        // Set macro 0 to start at position 0
        cls.macros[0] = Macro::new(0);

        let caps = Capabilities::default();
        let result = cls.mme_start(0, &caps, false, 0);
        assert_eq!(result, MacroStartResult::None);

        let mut state = DummyDeviceState;
        cls.call_mme(0, &mut state);
    }

    #[test]
    fn mme_push_argument_after_start() {
        let mut cls = GPFifoClass::new();
        cls.macro_code[0] = 0x0000_0090_i32;
        cls.macro_code[1] = 0x0000_0090_i32;
        cls.macro_code[2] = 0x0000_0090_i32;
        cls.macros[0] = Macro::new(0);

        let caps = Capabilities::default();
        cls.mme_start(0, &caps, false, 0);

        // Push an argument (engine should be created now)
        cls.mme_push_argument(0, 0x100, 42);
    }

    #[test]
    fn mme1_profile_separates_the_engine_from_the_macro() {
        /// Takes a while for everything but the first register.
        struct SlowEngine(Vec<(i32, i32)>);

        impl IDeviceState for SlowEngine {
            fn read(&self, _offset: i32) -> i32 {
                0
            }
            fn write(&mut self, offset: i32, data: i32) {
                std::thread::sleep(std::time::Duration::from_millis(5));
                self.0.push((offset, data));
            }
        }

        impl Mme2Target for SlowEngine {
            fn try_write_plain(&mut self, offset: i32, data: i32) -> bool {
                let is_plain = offset == 0;
                if is_plain {
                    self.0.push((offset, data));
                }
                is_plain
            }
        }

        let mut engine = SlowEngine(Vec::new());
        let mut target = TimedTarget {
            target: &mut engine,
            engine_ns: 0,
        };
        target.write(0, 1);
        assert_eq!(target.engine_ns, 0);
        target.write(4, 2);
        assert!(target.engine_ns >= 5_000_000);
        assert_eq!(engine.0, [(0, 1), (4, 2)], "each is written once");
    }

    #[test]
    fn mme1_profile_lists_the_hottest_slots() {
        let mut cls = GPFifoClass::new();
        for slot in 0..20 {
            cls.diag_mme1[slot] = Mme1SlotStats {
                calls: u64::from(slot != 7),
                total_ns: 1_000,
                exclusive_ns: (slot as u64 * 13) % 20,
            };
        }
        let hottest = cls.hottest_mme1_slots(12);
        assert_eq!(hottest.len(), 12);
        assert!(hottest.is_sorted_by(|a, b| a.1.exclusive_ns >= b.1.exclusive_ns));
        assert!(hottest.iter().all(|&(slot, _)| slot != 7), "never ran");

        // Up to the delay slot of the exit, once that is known.
        cls.macro_code[10..14].copy_from_slice(&[0x11, 0x91, 0x11, 0x11]);
        cls.macros[3] = Macro::new(10);
        assert_eq!(cls.mme1_code(3).len(), 64);
        cls.mme_start(3, &Capabilities::default(), false, 0);
        cls.call_mme(3, &mut DummyDeviceState);
        assert_eq!(cls.mme1_code(3), [0x11, 0x91, 0x11]);
        cls.log_mme1_stats();
    }

    /// Dummy device state for macro execution tests.
    struct DummyDeviceState;

    impl ryujinx_graphics_device::IDeviceState for DummyDeviceState {
        fn read(&self, _offset: i32) -> i32 {
            0
        }
        fn write(&mut self, _offset: i32, _data: i32) {}
    }

    impl Mme2Target for DummyDeviceState {}

    #[test]
    fn blocked_acquire_reports_what_it_waits_for() {
        let mm = make_test_memory();
        // `(SemaphoreD, SEM_EXECUTE, payload, blocked by, satisfied by)`. The
        // legacy and the Ampere operation are equivalent.
        let cases: [(u32, u32, u32, &[u32], &[u32]); 5] = [
            // Equal: getting past the payload does not count.
            (1, 0, 0x154, &[0x153, 0x155], &[0x154]),
            // Greater or equal, unsigned.
            (4 | 1 << 31, 2, 0x154, &[0, 0x153], &[0x154, u32::MAX]),
            // Greater or equal, wrapping around.
            (4, 3, 2, &[1, u32::MAX], &[2, 3, 0x8000_0001]),
            // Any bit in common.
            (8, 4, 0b110, &[0, 0b001], &[0b010, 0b111]),
            // No bit in common, which only Ampere has.
            (0, 5, 0b110, &[0b010], &[0, 0b001]),
        ];
        for (legacy, ampere, payload, blocking, satisfying) in cases {
            for (offset, address, operation) in [
                (offsets::SEMAPHORED, 0x2000, legacy),
                (offsets::SEM_EXECUTE, 0x3000, ampere),
            ] {
                if offset == offsets::SEMAPHORED && operation == 0 {
                    continue;
                }
                let mut cls = GPFifoClass::new();
                let state = cls.state.state_mut();
                state.semaphore_b = address as u32;
                state.semaphore_c = payload;
                state.reserved_5c = address as u32;
                state.reserved_64 = payload;
                let mut acquire = || {
                    let mode = SemaphoreAcquireMode::Yield;
                    cls.write_with_sem_mode(offset, operation as i32, Some(&mm), 0, mode)
                };

                for &value in blocking {
                    write_i32(&mm, address, value as i32);
                    let FifoRegisterAction::SemaphoreBlocked(wait) = acquire() else {
                        panic!("operation {operation:#x} is not blocked by {value:#x}");
                    };
                    assert!(!wait.is_satisfied(&mm));
                    for &value in satisfying {
                        write_i32(&mm, address, value as i32);
                        assert!(wait.is_satisfied(&mm), "{wait:?} by {value:#x}");
                    }
                }
                for &value in satisfying {
                    write_i32(&mm, address, value as i32);
                    assert_eq!(acquire(), FifoRegisterAction::Semaphored);
                }
            }
        }
    }
}
