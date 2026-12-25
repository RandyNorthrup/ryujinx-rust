// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU General Purpose FIFO class.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.GPFifo.GPFifoClass`.
//!
//! Handles FIFO register writes for semaphore operations, syncpoint
//! operations, MME macro loading and execution, and barrier commands.

use ryujinx_common::hash::Hash128;
use ryujinx_graphics_device::DeviceState;
use ryujinx_graphics_gal::Capabilities;

/// Whether per-macro Ampere `MMEv2` diagnostics are enabled (`RYUJINX_DIAG_STATS=1`).
fn diag_mme2_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
}

use crate::class_id::ClassId;
use crate::engine::gpfifo::gpfifo_class_state::GpFifoClassState;
use crate::engine::gpfifo::gpfifo_class_state_enums::{
    SemaphoredFormat, SemaphoredOperation, SemaphoredReduction, SemaphoredReleaseSize,
    SyncpointbOperation,
};
use crate::engine::mme::{Macro, MacroStartResult, Mme2SharedState, Mme2Target};
use crate::memory::MemoryManager;
use crate::synchronization::{SynchronizationManager, try_decode_syncpt_shim};

/// Number of macro slots.
const MACROS_COUNT: usize = 0x80;

/// Size of macro code memory (256 * 256 words).
const MACRO_CODE_SIZE: usize = 256 * 256;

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
    SemaphoreBlocked,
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

/// Internal outcome of a FIFO semaphore operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SemaphoreOutcome {
    Done,
    IncrementSyncpt(u32),
    Blocked,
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
    /// Macro code memory.
    macro_code: Vec<i32>,
    /// Per-slot Ampere `MMEv2` call counts when `RYUJINX_DIAG_STATS=1`.
    diag_mme2_calls: [u64; MACROS_COUNT],
    /// Per-slot Ampere `MMEv2` cumulative execution time (ns) when `RYUJINX_DIAG_STATS=1`.
    diag_mme2_ns: [u64; MACROS_COUNT],
    /// Per-slot Ampere `MMEv2` total pushed FIFO arguments when `RYUJINX_DIAG_STATS=1`.
    diag_mme2_args: [u64; MACROS_COUNT],
    /// Per-slot highest loaded macro instruction count (uploaded word count / 3).
    diag_mme2_loaded_insts: usize,
}

impl Drop for GPFifoClass {
    fn drop(&mut self) {
        if !self.is_ampere || !diag_mme2_enabled() {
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

        let total_ms = self.diag_mme2_ns.iter().sum::<u64>() as f64 / 1e6;
        eprintln!(
            "[diag-mme2] total_calls={total_calls} total={total_ms:.1}ms unique_slots={} loaded_insts={}",
            hot.len(),
            self.diag_mme2_loaded_insts,
        );
        let total_insts = self.macro_code.len() / 3;
        for &(slot, calls, ns, args) in hot.iter().take(20) {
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
            // SAFETY: `i32` is POD; hashing raw little-endian bytes for macro identification.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    slice.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(slice),
                )
            };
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
            if std::env::var_os("RYUJINX_DIAG_MME2_DUMP").is_some()
                && calls >= 100
                && inst_len <= 64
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
            macro_code: vec![0; MACRO_CODE_SIZE],
            diag_mme2_calls: [0; MACROS_COUNT],
            diag_mme2_ns: [0; MACROS_COUNT],
            diag_mme2_args: [0; MACROS_COUNT],
            diag_mme2_loaded_insts: 0,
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
                        SemaphoreOutcome::Blocked => FifoRegisterAction::SemaphoreBlocked,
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
                        SemaphoreOutcome::Blocked => FifoRegisterAction::SemaphoreBlocked,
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

    /// Returns `true` if writing `data` to `offset` will release a CPU-visible
    /// memory semaphore (as opposed to a syncpoint shim, which uses
    /// `HostSyncFlags::STRICT_SYNCPOINT`).
    #[must_use]
    pub fn is_memory_semaphore_release(&self, offset: i32, data: i32) -> bool {
        match offset {
            offsets::SEMAPHORED => {
                matches!(data & 0x1F, 2 | 16)
                    && try_decode_syncpt_shim(self.semaphore_address()).is_none()
            }
            offsets::SEM_EXECUTE => {
                if !matches!(data & 0x7, 1 | 6) {
                    return false;
                }
                let st = self.state.state();
                let addr = (u64::from(st.reserved_60 & 0x1_FFFF) << 32)
                    | u64::from(st.reserved_5c & 0xFFFF_FFFC);
                try_decode_syncpt_shim(addr).is_none()
            }
            _ => false,
        }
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
                let check = || -> (bool, i32) {
                    // SAFETY: Reading 32-bit semaphore word from GPU-mapped memory.
                    let mem: i32 = unsafe { memory.read_val(address, false) };
                    let satisfied = match op {
                        SemaphoredOperation::Acquire => mem == value,
                        SemaphoredOperation::AcqGeq => {
                            if signed {
                                mem.wrapping_sub(value) >= 0
                            } else {
                                (mem as u32) >= (value as u32)
                            }
                        }
                        SemaphoredOperation::AcqAnd => (mem & value) != 0,
                        _ => true,
                    };
                    (satisfied, mem)
                };
                let (satisfied, mut last_mem) = check();
                if satisfied {
                    return SemaphoreOutcome::Done;
                }
                match sem_mode {
                    SemaphoreAcquireMode::Yield => return SemaphoreOutcome::Blocked,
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
                let check = || -> (bool, u64) {
                    if is_64bit {
                        // SAFETY: Verified mapped 64-bit semaphore address.
                        let mem: u64 = unsafe { memory.read_val(address, false) };
                        let ok = match op {
                            0 => mem == payload64,
                            2 => mem >= payload64,
                            3 => (mem.wrapping_sub(payload64) as i64) >= 0,
                            4 => (mem & payload64) != 0,
                            5 => (mem & payload64) == 0,
                            _ => true,
                        };
                        (ok, mem)
                    } else {
                        // SAFETY: Verified mapped 32-bit semaphore address.
                        let mem: u32 = unsafe { memory.read_val(address, false) };
                        let ok = match op {
                            0 => mem == payload_lo,
                            2 => mem >= payload_lo,
                            3 => (mem.wrapping_sub(payload_lo) as i32) >= 0,
                            4 => (mem & payload_lo) != 0,
                            5 => (mem & payload_lo) == 0,
                            _ => true,
                        };
                        (ok, u64::from(mem))
                    }
                };
                let (satisfied, mut last_mem) = check();
                if satisfied {
                    return SemaphoreOutcome::Done;
                }
                match sem_mode {
                    SemaphoreAcquireMode::Yield => return SemaphoreOutcome::Blocked,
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
                    let want = if is_64bit {
                        payload64
                    } else {
                        u64::from(payload_lo)
                    };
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
            if self.is_ampere && diag_mme2_enabled() && index < MACROS_COUNT {
                self.diag_mme2_args[index] += 1;
            }
        }
    }

    /// Pushes consecutive command buffer words, the first one located at
    /// `gpu_va`, to a macro's execution engine FIFO.
    pub fn mme_push_arguments(&mut self, index: usize, gpu_va: u64, arguments: &[i32]) {
        if let Some(m) = self.macros.get_mut(index) {
            m.push_arguments(gpu_va, arguments);
            if self.is_ampere && diag_mme2_enabled() && index < MACROS_COUNT {
                self.diag_mme2_args[index] += arguments.len() as u64;
            }
        }
    }

    /// Drains the arguments queued for a macro.
    #[cfg(test)]
    pub fn take_macro_arguments(&mut self, index: usize) -> Vec<crate::engine::mme::FifoWord> {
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
        // SAFETY: `i32` is POD; hashing raw little-endian bytes for macro identification.
        let bytes = unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
        };
        Hash128::compute(bytes) == EXPECTED
    }

    /// Executes a pending macro via the MME interpreter (Maxwell `MMEv1` or Ampere `MMEv2`).
    pub fn call_mme(&mut self, index: usize, state: &mut dyn Mme2Target) {
        self.call_mme_with_context(index, state, None, None);
    }

    /// Executes a pending macro with optional GPU memory and syncpoint access
    /// (needed for Ampere `MMEv2` DMA reads/writes and syncpoint shim writes).
    pub fn call_mme_with_context(
        &mut self,
        index: usize,
        state: &mut dyn Mme2Target,
        memory: Option<&MemoryManager>,
        sync: Option<&SynchronizationManager>,
    ) {
        if let Some(m) = self.macros.get_mut(index) {
            if self.is_ampere {
                let t0 = diag_mme2_enabled().then(std::time::Instant::now);
                m.execute_mme2(&self.macro_code, &mut self.mme2_shared, state, memory, sync);
                if let Some(t0) = t0 {
                    let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(0);
                    if index < MACROS_COUNT {
                        self.diag_mme2_calls[index] += 1;
                        self.diag_mme2_ns[index] += elapsed_ns;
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
            } else {
                m.execute(&self.macro_code, state);
            }
        }
    }

    /// If slot `index` has a pending matched HLE macro, invokes `f` with its
    /// `(function, arg0, &mut fifo)` in place (zero FIFO reallocation) and
    /// returns `true`.
    pub fn execute_pending_hle<F>(&mut self, index: usize, f: F) -> bool
    where
        F: FnOnce(
            crate::engine::mme::MacroHleFunctionName,
            i32,
            &mut std::collections::VecDeque<crate::engine::mme::FifoWord>,
        ),
    {
        self.macros
            .get_mut(index)
            .is_some_and(|m| m.execute_pending_hle(f))
    }

    /// Like [`Self::execute_pending_hle`], also supplying `arg0`'s GPU VA.
    pub fn execute_pending_hle_with_va<F>(&mut self, index: usize, f: F) -> bool
    where
        F: FnOnce(
            crate::engine::mme::MacroHleFunctionName,
            i32,
            u64,
            &mut std::collections::VecDeque<crate::engine::mme::FifoWord>,
        ),
    {
        self.macros
            .get_mut(index)
            .is_some_and(|m| m.execute_pending_hle_with_va(f))
    }

    /// Like [`Self::execute_pending_hle_with_va`], also borrowing the channel's
    /// persistent [`Mme2SharedState`] in place for native Ampere `MMEv2` HLEs.
    pub fn execute_pending_hle_with_mme2<F>(&mut self, index: usize, f: F) -> bool
    where
        F: FnOnce(
            crate::engine::mme::MacroHleFunctionName,
            i32,
            u64,
            &mut std::collections::VecDeque<crate::engine::mme::FifoWord>,
            &mut Mme2SharedState,
        ),
    {
        let shared = &mut self.mme2_shared;
        self.macros.get_mut(index).is_some_and(|m| {
            m.execute_pending_hle_with_va(|func, arg0, va, fifo| {
                f(func, arg0, va, fifo, shared);
            })
        })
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

    /// Dummy device state for macro execution tests.
    struct DummyDeviceState;

    impl ryujinx_graphics_device::IDeviceState for DummyDeviceState {
        fn read(&self, _offset: i32) -> i32 {
            0
        }
        fn write(&mut self, _offset: i32, _data: i32) {}
    }

    impl Mme2Target for DummyDeviceState {}
}
