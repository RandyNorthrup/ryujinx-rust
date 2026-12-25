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
use crate::engine::gpfifo::{CompressedMethod, SecOp};
use crate::engine::mme::MacroStartResult;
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

/// Method offset for inline-to-memory data loading.
const LOAD_INLINE_DATA_METHOD_OFFSET: i32 = 0x6d;
/// Method offset for uniform buffer update data (3D class, 16 alias words `0x8e4..0x8f4`).
const UNIFORM_BUFFER_UPDATE_DATA_METHOD_OFFSET: i32 = 0x8e4;
/// Exclusive end method offset for uniform buffer update data aliases.
const UNIFORM_BUFFER_UPDATE_DATA_METHOD_END: i32 = 0x8f4;

/// Longest time to wait for a syncpoint. It never being reached would otherwise
/// block the channel forever (same limit as
/// [`SynchronizationManager::wait_on_syncpoint`]).
const SYNCPOINT_WAIT_TIMEOUT: Duration = Duration::from_secs(1);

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
    /// Notes that the channel accessed a semaphore or waited on a syncpoint, so
    /// that it has to see everything the guest CPU wrote up to now.
    fn note_cpu_sync(&self) {}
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
    /// Applies as many leading packets of `words` as possible that only write
    /// self-contained subchannel-0 registers, returning the number of words
    /// consumed. `words` starts at a packet header.
    ///
    /// Purely an optimization: returning 0 (the default) sends every packet
    /// through [`Self::write_subchannel`] / [`Self::write_subchannel0_batch`].
    fn write_subchannel0_packets(&self, _words: &[i32]) -> usize {
        0
    }
    /// Bulk load inline data to a subchannel engine.
    fn load_inline_data(&self, subchannel: i32, data: &[i32]);
    /// Fast constant buffer update on subchannel 0 (3D class).
    fn constant_buffer_update(&self, data: &[i32]);
    /// Flush dirty UBOs on the 3D class.
    fn flush_ubo_dirty(&self);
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
}

impl GPFifoProcessor {
    /// Creates a new FIFO command processor.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fifo_class: GPFifoClass::new(),
            dma_state: DmaState::default(),
            syncpoint_wait: None,
        }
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

    fn process_inner<C: ProcessorContext + ?Sized>(
        &mut self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        ctx: &C,
        default_sem_mode: SemaphoreAcquireMode,
        mut force_first_sem: bool,
    ) -> Option<usize> {
        let mut index = 0;
        while index < command_buffer.len() {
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

                // Batch contiguous subchannel-0 (3D) method bursts that stay
                // entirely within the engine register range (`0x60..0xe00`) so
                // the channel context locks `ThreeDClass` once per burst
                // instead of per 32-bit register word.
                if self.dma_state.sub_channel == 0
                    && self.dma_state.method_count > 1
                    && self.dma_state.method >= ENGINE_METHOD_START
                    && self.dma_state.method < MACRO_METHOD_START
                {
                    let available = (command_buffer.len() - index) as i32;
                    let mut count = self.dma_state.method_count.min(available);
                    if !self.dma_state.non_incrementing && !self.dma_state.increment_once {
                        count = count.min(MACRO_METHOD_START - self.dma_state.method);
                    }
                    if count > 1 {
                        let slice = &command_buffer[index..index + count as usize];
                        ctx.write_subchannel0_batch(
                            self.dma_state.method,
                            self.dma_state.non_incrementing,
                            self.dma_state.increment_once,
                            slice,
                            &mut self.fifo_class,
                        );
                        if !self.dma_state.non_incrementing {
                            if self.dma_state.increment_once {
                                self.dma_state.method += 1;
                                self.dma_state.non_incrementing = true;
                            } else {
                                self.dma_state.method += count;
                            }
                        }
                        self.dma_state.method_count -= count;
                        index += count as usize;
                        continue;
                    }
                }

                // Queue a macro's argument words in one go. The final word is
                // left to `send`, which runs the macro.
                if self.dma_state.non_incrementing
                    && self.dma_state.method_count > 1
                    && self.dma_state.method >= MACRO_METHOD_START
                    && (self.dma_state.method & 1) != 0
                {
                    let available = command_buffer.len() - index;
                    let count = (self.dma_state.method_count as usize - 1).min(available);
                    self.fifo_class.mme_push_arguments(
                        ((self.dma_state.method >> 1) & MACRO_INDEX_MASK) as usize,
                        gpu_va,
                        &command_buffer[index..index + count],
                    );
                    self.dma_state.method_count -= count as i32;
                    index += count;
                    continue;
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
                    ctx,
                ) {
                    ctx.flush_ubo_dirty();
                    return Some(index);
                }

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

                if meth.method_subchannel() == 0
                    && (ENGINE_METHOD_START..MACRO_METHOD_START).contains(&meth.method_address())
                {
                    let consumed = ctx.write_subchannel0_packets(&command_buffer[index..]);
                    if consumed != 0 {
                        index += consumed;
                        continue;
                    }
                }

                if self.try_fast_uniform_buffer_update(&meth, command_buffer, index, ctx) {
                    index += meth.method_count() as usize;
                    index += 1;
                    continue;
                }

                match meth.sec_op() {
                    SecOp::IncMethod | SecOp::NonIncMethod | SecOp::OneInc => {
                        self.dma_state.method = meth.method_address();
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
                                ctx.set_flush_skips(count);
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
                            meth.method_address(),
                            meth.immd_data(),
                            meth.method_subchannel(),
                            true,
                            sem_mode,
                            &mut force_first_sem,
                            ctx,
                        ) {
                            ctx.flush_ubo_dirty();
                            return Some(index);
                        }
                    }
                    _ => {}
                }
            }

            index += 1;
        }

        ctx.flush_ubo_dirty();
        None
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
        ctx: &C,
    ) -> bool {
        static PB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *PB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_PB_TRACE").is_some())
            && !(ENGINE_METHOD_START..MACRO_METHOD_START).contains(&offset)
        {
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
            if self
                .fifo_class
                .is_memory_semaphore_release(byte_offset, argument)
            {
                ctx.create_host_sync_if_needed(HostSyncFlags::NONE);
            }
            let action = self.fifo_class.write_with_sem_mode(
                byte_offset,
                argument,
                Some(ctx.memory_manager()),
                ctx.get_timestamp(),
                sem_mode,
            );
            if action == FifoRegisterAction::SemaphoreBlocked {
                return true;
            }
            if matches!(action, FifoRegisterAction::Semaphored) {
                ctx.note_cpu_sync();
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
                ctx.note_cpu_sync();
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
                    ctx.set_flush_skips(count);
                }
            }

            if is_last_call {
                ctx.set_flush_skips(0);
                ctx.execute_macro(sub_channel, macro_index, &mut self.fifo_class);
                ctx.perform_deferred_draws();
            }
        }
        false
    }

    /// Handles the action returned by a FIFO class register write.
    fn handle_fifo_action<C: ProcessorContext + ?Sized>(
        &mut self,
        action: FifoRegisterAction,
        ctx: &C,
    ) {
        match action {
            FifoRegisterAction::Syncpointb(sp) => {
                match sp {
                    SyncpointbAction::Increment { id } => {
                        ctx.refresh_modified_textures();
                        ctx.create_host_sync_if_needed(HostSyncFlags::STRICT_SYNCPOINT);
                        ctx.synchronization().increment_syncpoint(id);
                    }
                    // The wait is over by the time this is called.
                    SyncpointbAction::Wait { .. } | SyncpointbAction::None => {}
                }
                ctx.advance_sequence();
            }
            FifoRegisterAction::WaitForIdle => {
                ctx.perform_deferred_draws();
                ctx.pipeline_barrier();
            }
            FifoRegisterAction::SetReference => {
                ctx.pipeline_command_buffer_barrier();
                ctx.create_host_sync_if_needed(HostSyncFlags::STRICT);
            }
            FifoRegisterAction::SetMmeShadowRamControl(control) => {
                ctx.set_shadow_ram_control(control);
            }
            FifoRegisterAction::SetAmpereMode(enabled) => {
                ctx.set_ampere_mode(enabled);
            }
            FifoRegisterAction::Semaphored
            | FifoRegisterAction::SemaphoreBlocked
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
        refresh_tex_count: AtomicU32,
        cpu_sync_count: AtomicU32,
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
                refresh_tex_count: AtomicU32::new(0),
                cpu_sync_count: AtomicU32::new(0),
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
        fn create_host_sync_if_needed(&self, _flags: HostSyncFlags) {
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
    fn semaphore_acquire_notes_cpu_sync_once_it_succeeds() {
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
        assert_eq!(ctx.cpu_sync_count.load(Ordering::SeqCst), 0);

        // SAFETY: The address is mapped by `MockContext`.
        unsafe { ctx.mm.write_val(0x2000, 7i32) };
        assert_eq!(proc.process_yieldable(0, &commands[4..], &ctx, false), None);
        assert_eq!(ctx.cpu_sync_count.load(Ordering::SeqCst), 1);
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
    fn set_reference_triggers_cmd_barrier() {
        let mut proc = GPFifoProcessor::new();
        let ctx = MockContext::new();

        // SetReference byte offset = 0x50, method offset = 0x50/4 = 0x14
        let commands = vec![inc_method(0, 0x50 / 4, 1), 0];

        proc.process(0, &commands, &ctx);

        assert!(ctx.cmd_barrier_count.load(Ordering::SeqCst) >= 1);
        assert!(ctx.host_sync_count.load(Ordering::SeqCst) >= 1);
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
}
