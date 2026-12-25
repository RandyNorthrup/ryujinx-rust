// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU FIFO command buffer device.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.GPFifo.GPFifoDevice`.
//!
//! The FIFO device manages a concurrent queue of command buffers submitted
//! by GPU channels.  The main GPU thread calls `GPFifoDevice::dispatch_calls`
//! in a loop to drain the queue and process commands.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::{Duration, Instant};

use crossbeam::queue::SegQueue;
use parking_lot::{Condvar, Mutex};

use super::{Entry1Sync, GpEntry};
use crate::memory::MemoryManager;

// ---------------------------------------------------------------------------
// Command buffer types
// ---------------------------------------------------------------------------

/// Whether a command buffer was prefetched into host memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommandBufferType {
    /// Words were eagerly copied into a host `Vec`.
    Prefetch,
    /// Words are fetched lazily from GPU memory on dispatch.
    NoPrefetch,
}

/// A command buffer entry in the FIFO queue.
///
/// Each entry is tagged with the processor that should handle it and
/// optionally carries pre-fetched command words.
struct CommandBuffer {
    /// Processor that owns this command buffer's channel.
    processor: Arc<dyn FifoProcessor>,
    /// Whether the words are pre-fetched.
    cb_type: CommandBufferType,
    /// Pre-fetched words (populated for [`CommandBufferType::Prefetch`]).
    words: Option<Vec<i32>>,
    /// GPU virtual address of the entry.
    entry_address: u64,
    /// Number of 32-bit words in the entry.
    entry_count: u32,
    /// Whether this is the first entry of a submission.
    starts_submission: bool,
}

impl CommandBuffer {
    /// Reads command words directly into the start of `scratch` from GPU memory
    /// without intermediate byte-buffer allocations.
    ///
    /// `scratch` only ever grows, as entry sizes vary a lot and clearing it anew
    /// for most of them costs as much as the read itself.
    fn read_words_into<'a>(
        mm: &MemoryManager,
        address: u64,
        count: u32,
        flush: bool,
        scratch: &'a mut Vec<i32>,
    ) -> &'a [i32] {
        let word_count = count as usize;
        if scratch.len() < word_count {
            scratch.resize(word_count, 0);
        }
        let words = &mut scratch[..word_count];
        if word_count == 0 {
            return words;
        }
        // SAFETY: `words` has `word_count` initialized `i32`s (`word_count * 4` bytes).
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), word_count * 4)
        };
        mm.read_bytes_into(address, bytes, flush);
        #[cfg(target_endian = "big")]
        for w in words.iter_mut() {
            *w = i32::from_le(*w);
        }
        words
    }

    /// Reads command words from GPU memory.
    fn get_words(mm: &MemoryManager, address: u64, count: u32, flush: bool) -> Vec<i32> {
        let mut out = Vec::with_capacity(count as usize);
        Self::read_words_into(mm, address, count, flush, &mut out);
        out
    }

    /// Eagerly fetches command words into host memory.
    fn prefetch(&mut self, mm: &MemoryManager) {
        self.words = Some(Self::get_words(
            mm,
            self.entry_address,
            self.entry_count,
            true,
        ));
    }
}

// ---------------------------------------------------------------------------
// Processor trait
// ---------------------------------------------------------------------------

/// Processes command buffers of one channel in a row.
///
/// Handed out by [`FifoProcessor::with_session`], so that the channel only has to
/// lock its state once for all of them.
pub trait FifoSession {
    /// See [`FifoProcessor::process_yieldable`].
    fn process_yieldable(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        force_first_sem: bool,
    ) -> Option<usize>;

    /// Called ahead of the first command buffer of every submission.
    fn begin_submission(&self) {}

    /// Releases everything that is shared with other channels and threads until
    /// the next command buffer.
    fn release_shared(&self) {}
}

/// [`FifoSession`] of processors that do not keep anything locked.
struct UnlockedSession<'a, P: FifoProcessor + ?Sized>(&'a P);

impl<P: FifoProcessor + ?Sized> FifoSession for UnlockedSession<'_, P> {
    fn process_yieldable(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        force_first_sem: bool,
    ) -> Option<usize> {
        self.0
            .process_yieldable(base_gpu_va, command_buffer, force_first_sem)
    }
}

/// Trait for command buffer processors (implemented by `GPFifoProcessor`).
///
/// This trait abstracts the processor interface needed by the FIFO device
/// so that the device doesn't depend on concrete engine types.
pub trait FifoProcessor: Send + Sync {
    /// Returns a reference to the channel's GPU memory manager.
    fn memory_manager(&self) -> &MemoryManager;

    /// Marks all engine state as dirty (called on channel switch).
    fn force_all_dirty(&self);

    /// Processes a command buffer.
    ///
    /// `base_gpu_va` is the GPU virtual address of the first word.
    /// `command_buffer` contains the command words to execute.
    fn process(&self, base_gpu_va: u64, command_buffer: &[i32]);

    /// Processes a command buffer cooperatively, returning `Some(resume_index)`
    /// if the channel blocked on an unsatisfied cross-channel GPU semaphore
    /// acquire or syncpoint wait.
    fn process_yieldable(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        _force_first_sem: bool,
    ) -> Option<usize> {
        self.process(base_gpu_va, command_buffer);
        None
    }

    /// Calls `run` once with a session to process any number of command buffers.
    ///
    /// Nothing else may be called on the processor from within `run`, except for
    /// [`Self::memory_manager`].
    fn with_session(&self, run: &mut dyn FnMut(&dyn FifoSession)) {
        run(&UnlockedSession(self));
    }

    /// Whether the channel yielded on a syncpoint that was not reached yet, so
    /// that there is no point in trying to resume it.
    fn is_waiting_on_syncpoint(&self) -> bool {
        false
    }
}

/// Per-channel queue state for a channel paused on an unsatisfied GPU semaphore
/// or syncpoint wait.
struct BlockedChannel {
    /// Channel processor identity (`Arc::as_ptr` thin address).
    key: usize,
    /// Timestamp when this channel first blocked on its current semaphore.
    blocked_since: Instant,
    /// FIFO command buffers for this channel; `pending[0]` holds the remaining
    /// unconsumed words starting at the blocked semaphore command.
    pending: VecDeque<CommandBuffer>,
}

static DIAG_SEM_YIELDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DIAG_SEM_FORCE_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Returns `(sem_yields, sem_force_steps)` recorded by `GPFifoDevice` for diagnostics.
#[must_use]
pub fn diag_sem_stats() -> (u64, u64) {
    (
        DIAG_SEM_YIELDS.load(Ordering::Relaxed),
        DIAG_SEM_FORCE_STEPS.load(Ordering::Relaxed),
    )
}

/// Outcome of running a single [`CommandBuffer`] in [`GPFifoDevice::run_cb`].
enum RunCbOutcome {
    Completed,
    Yielded { tail: CommandBuffer, advanced: bool },
}

/// Command buffers run before letting go of what the channel shares with others.
const MAX_BATCH_ENTRIES: usize = 32;
/// Command words run before letting go of what the channel shares with others.
const MAX_BATCH_WORDS: usize = 8192;

// ---------------------------------------------------------------------------
// GPFifoDevice
// ---------------------------------------------------------------------------

/// GPU push buffer FIFO device.
///
/// Owns the concurrent command buffer queue and dispatch loop.
/// Channels push command buffers via [`push_entries`](Self::push_entries)
/// and the GPU thread drains them via [`dispatch_calls`](Self::dispatch_calls).
pub struct GPFifoDevice {
    /// Lock-free command buffer queue.
    command_buffer_queue: SegQueue<CommandBuffer>,
    /// Previous channel processor (for dirty-state detection on switch).
    prev_channel_processor: Mutex<Option<*const dyn FifoProcessor>>,
    /// Whether the IB (indirect buffer) engine is enabled.
    ib_enable: bool,
    /// Signaling mechanism for new entries.
    signal: Arc<(Mutex<bool>, Condvar)>,
    /// Interrupt flag -- stops the dispatch loop early.
    interrupt: AtomicBool,
    /// Number of command buffer flushes to skip.
    flush_skips: AtomicI32,
    /// Channels currently yielded on cross-channel GPU semaphore acquires.
    blocked_channels: Mutex<Vec<BlockedChannel>>,
    /// Lock-free mirror of `!blocked_channels.is_empty()` for `wait_for_commands`.
    has_blocked: AtomicBool,
    /// Unexecuted ready command buffers preserved across an early `interrupt()`
    /// exit from [`dispatch_calls`](Self::dispatch_calls) so no FIFO entries are
    /// ever dropped or reordered when a frame-ready callback interrupts mid-batch.
    pending_ready: Mutex<VecDeque<CommandBuffer>>,
    /// Lock-free mirror of `!pending_ready.is_empty()` for `wait_for_commands`.
    has_ready: AtomicBool,
}

// SAFETY: The raw pointer in `prev_channel_processor` is only used for
// identity comparison (pointer equality), never dereferenced across threads.
unsafe impl Send for GPFifoDevice {}
unsafe impl Sync for GPFifoDevice {}

impl GPFifoDevice {
    /// Creates a new FIFO device.
    #[must_use]
    pub fn new() -> Self {
        Self {
            command_buffer_queue: SegQueue::new(),
            prev_channel_processor: Mutex::new(None),
            ib_enable: true,
            signal: Arc::new((Mutex::new(false), Condvar::new())),
            interrupt: AtomicBool::new(false),
            flush_skips: AtomicI32::new(0),
            blocked_channels: Mutex::new(Vec::new()),
            has_blocked: AtomicBool::new(false),
            pending_ready: Mutex::new(VecDeque::new()),
            has_ready: AtomicBool::new(false),
        }
    }

    /// Signals that new command buffer entries are available.
    ///
    /// Wakes the GPU thread if it is blocked in [`wait_for_commands`](Self::wait_for_commands).
    pub fn signal_new_entries(&self) {
        let (lock, cvar) = &*self.signal;
        let mut signaled = lock.lock();
        *signaled = true;
        cvar.notify_one();
    }

    /// Drops all queued, pending, and blocked channel processors on shutdown so
    /// every channel's `Arc<dyn FifoProcessor>` releases cleanly before GPU exit.
    pub fn clear_on_stop(&self) {
        while self.command_buffer_queue.pop().is_some() {}
        self.pending_ready.lock().clear();
        self.has_ready.store(false, Ordering::Release);
        self.blocked_channels.lock().clear();
        self.has_blocked.store(false, Ordering::Release);
        *self.prev_channel_processor.lock() = None;
    }

    /// Pushes a host-originated command buffer (already in host memory).
    pub fn push_host_command_buffer(
        &self,
        processor: Arc<dyn FifoProcessor>,
        command_buffer: Vec<i32>,
    ) {
        let count = command_buffer.len() as u32;
        self.command_buffer_queue.push(CommandBuffer {
            processor,
            cb_type: CommandBufferType::Prefetch,
            words: Some(command_buffer),
            entry_address: u64::MAX,
            entry_count: count,
            starts_submission: true,
        });
    }

    /// Creates a [`CommandBuffer`] from a GPU FIFO entry.
    fn create_command_buffer(processor: Arc<dyn FifoProcessor>, entry: GpEntry) -> CommandBuffer {
        let cb_type = if entry.entry1_sync() == Entry1Sync::Wait {
            CommandBufferType::NoPrefetch
        } else {
            CommandBufferType::Prefetch
        };

        let start_address =
            ((entry.entry0_get() as u64) << 2) | ((entry.entry1_get_hi() as u64) << 32);

        CommandBuffer {
            processor,
            cb_type,
            words: None,
            entry_address: start_address,
            entry_count: entry.entry1_length() as u32,
            starts_submission: false,
        }
    }

    /// Pushes GPU FIFO entries from a channel.
    ///
    /// Entries before the first barrier are eagerly prefetched into host memory.
    pub fn push_entries(&self, processor: Arc<dyn FifoProcessor>, entries: &[u64]) {
        let mm = processor.memory_manager();
        let mut before_barrier = true;

        for (i, &raw_entry) in entries.iter().enumerate() {
            // Reinterpret u64 as GpEntry (two u32 words, little-endian).
            let entry = GpEntry {
                entry0: raw_entry as u32,
                entry1: (raw_entry >> 32) as u32,
            };
            let mut cb = Self::create_command_buffer(Arc::clone(&processor), entry);
            cb.starts_submission = i == 0;

            if before_barrier && cb.cb_type == CommandBufferType::Prefetch {
                cb.prefetch(mm);
            }
            if cb.cb_type == CommandBufferType::NoPrefetch {
                before_barrier = false;
            }

            self.command_buffer_queue.push(cb);
        }
    }

    /// Blocks until command buffers are available or the 8 ms timeout elapses.
    ///
    /// Returns `true` if there are command buffers to process.
    pub fn wait_for_commands(&self) -> bool {
        self.wait_for_commands_timeout(Duration::from_millis(8))
    }

    /// Blocks until command buffers are available or `timeout` elapses.
    ///
    /// Loops over spurious condvar wakeups until signaled or `deadline` passes.
    pub fn wait_for_commands_timeout(&self, timeout: Duration) -> bool {
        if !self.command_buffer_queue.is_empty() || self.has_ready.load(Ordering::Acquire) {
            return true;
        }

        let has_blocked = self.has_blocked.load(Ordering::Acquire);
        let effective_timeout = if has_blocked {
            timeout.min(Duration::from_millis(1))
        } else {
            timeout
        };
        let deadline = Instant::now() + effective_timeout;
        let (lock, cvar) = &*self.signal;
        let mut signaled = lock.lock();
        while !*signaled {
            if cvar.wait_until(&mut signaled, deadline).timed_out() {
                break;
            }
        }
        *signaled = false;
        drop(signaled);

        !self.command_buffer_queue.is_empty()
            || self.has_ready.load(Ordering::Acquire)
            || has_blocked
    }

    /// Executes `first` and any command buffers of the same channel that directly
    /// follow it in `queue`, until one of them yields.
    ///
    /// Tiny entries are common, so the channel state is locked once for all of
    /// them. Returns the outcome of the last one that was run, `advanced` meaning
    /// that anything was executed at all.
    fn run_batch(
        &self,
        first: CommandBuffer,
        force_first_sem: bool,
        queue: &mut VecDeque<CommandBuffer>,
        scratch_words: &mut Vec<i32>,
    ) -> RunCbOutcome {
        let processor = Arc::clone(&first.processor);

        // Detect channel switch and force all state dirty.
        {
            let processor_ptr: *const dyn FifoProcessor = &*processor;
            let mut prev = self.prev_channel_processor.lock();
            let switched = prev.is_none_or(|p| !std::ptr::eq(p, processor_ptr));
            if switched {
                *prev = Some(processor_ptr);
                processor.force_all_dirty();
            }
        }

        let mut next = Some((first, force_first_sem));
        let mut outcome = RunCbOutcome::Completed;
        processor.with_session(&mut |session| {
            let mut any_completed = false;
            let mut entries = 0usize;
            let mut words = 0usize;
            while let Some((entry, force)) = next.take() {
                entries += 1;
                words += entry.entry_count as usize;
                match self.run_cb(session, entry, force, scratch_words) {
                    RunCbOutcome::Completed => any_completed = true,
                    RunCbOutcome::Yielded { tail, advanced } => {
                        outcome = RunCbOutcome::Yielded {
                            tail,
                            advanced: advanced || any_completed,
                        };
                        return;
                    }
                }

                if !self.ib_enable
                    || self.interrupt.load(Ordering::Acquire)
                    || !queue
                        .front()
                        .is_some_and(|cb| Arc::ptr_eq(&cb.processor, &processor))
                {
                    return;
                }
                if entries >= MAX_BATCH_ENTRIES || words >= MAX_BATCH_WORDS {
                    session.release_shared();
                    entries = 0;
                    words = 0;
                }
                next = queue.pop_front().map(|cb| (cb, false));
            }
        });
        outcome
    }

    /// Executes one [`CommandBuffer`] cooperatively, returning `Yielded` with
    /// the unconsumed tail if it hit an unsatisfied GPU semaphore acquire or
    /// syncpoint wait.
    fn run_cb(
        &self,
        session: &dyn FifoSession,
        entry: CommandBuffer,
        force_first_sem: bool,
        scratch_words: &mut Vec<i32>,
    ) -> RunCbOutcome {
        if entry.starts_submission {
            session.begin_submission();
        }

        let flush_command_buffer = if entry.words.is_none() {
            let skips = self.flush_skips.load(Ordering::Acquire);
            if skips != 0 {
                self.flush_skips.fetch_sub(1, Ordering::AcqRel);
                false
            } else {
                true
            }
        } else {
            false
        };

        let processor = Arc::clone(&entry.processor);
        let entry_address = entry.entry_address;
        let entry_count = entry.entry_count;
        let prefetched = entry.words;

        static PB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let pb_trace = *PB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_PB_TRACE").is_some());

        let mut lazy_words: &[i32] = &[];
        let resume = if let Some(ref words) = prefetched {
            if pb_trace {
                let head: Vec<String> = words
                    .iter()
                    .take(32)
                    .map(|w| format!("{:#010x}", *w as u32))
                    .collect();
                eprintln!(
                    "[gpu-pb] addr={entry_address:#x} words={} (prefetch) head=[{}]",
                    words.len(),
                    head.join(", ")
                );
            }
            let r = session.process_yieldable(entry_address, words, force_first_sem);
            if pb_trace {
                eprintln!("[gpu-pb] done addr={entry_address:#x} yield={r:?}");
            }
            r
        } else {
            // Reading may have to wait for the GPU to write the words first.
            session.release_shared();
            lazy_words = CommandBuffer::read_words_into(
                processor.memory_manager(),
                entry_address,
                entry_count,
                flush_command_buffer,
                scratch_words,
            );
            if crate::engine::vdec_trace_enabled()
                && entry_address >= 0x1a95_0000_00
                && matches!(entry_count, 3 | 5 | 11 | 15 | 27)
            {
                static BE7_PB_CNT: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                let n = BE7_PB_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 32 {
                    let ws: Vec<String> = lazy_words
                        .iter()
                        .take(32)
                        .map(|w| format!("{:#010x}", *w as u32))
                        .collect();
                    eprintln!(
                        "[be7-pb] #{n} va={entry_address:#x}(cpu={:#x}) words={} w=[{}]",
                        processor.memory_manager().translate(entry_address),
                        lazy_words.len(),
                        ws.join(",")
                    );
                }
            }
            if pb_trace {
                let head: Vec<String> = lazy_words
                    .iter()
                    .take(32)
                    .map(|w| format!("{:#010x}", *w as u32))
                    .collect();
                eprintln!(
                    "[gpu-pb] addr={entry_address:#x} words={} (lazy) head=[{}]",
                    lazy_words.len(),
                    head.join(", ")
                );
            }
            let r = session.process_yieldable(entry_address, lazy_words, force_first_sem);
            if pb_trace {
                eprintln!("[gpu-pb] done addr={entry_address:#x} yield={r:?}");
            }
            r
        };

        if let Some(resume_idx) = resume {
            let remaining: Vec<i32> = if let Some(words) = prefetched {
                if resume_idx == 0 {
                    words
                } else {
                    words[resume_idx..].to_vec()
                }
            } else {
                lazy_words[resume_idx..].to_vec()
            };
            let rem_count = remaining.len() as u32;
            RunCbOutcome::Yielded {
                tail: CommandBuffer {
                    processor,
                    cb_type: CommandBufferType::Prefetch,
                    words: Some(remaining),
                    entry_address: entry_address.wrapping_add((resume_idx as u64) * 4),
                    entry_count: rem_count,
                    starts_submission: false,
                },
                advanced: resume_idx > 0,
            }
        } else {
            RunCbOutcome::Completed
        }
    }

    /// Dispatches all queued command buffers.
    ///
    /// `run_deferred` is called once at the start to execute any pending
    /// deferred actions (typically from `GpuContext::run_deferred_actions`),
    /// and returns whether there were any.
    ///
    /// Returns whether a deferred action ran or any command was executed, i.e.
    /// whether there may be new renderer commands to flush.
    pub fn dispatch_calls(&self, run_deferred: &dyn Fn() -> bool) -> bool {
        let mut progressed = run_deferred();

        let mut blocked = std::mem::take(&mut *self.blocked_channels.lock());
        let mut ready = std::mem::take(&mut *self.pending_ready.lock());
        self.has_ready.store(false, Ordering::Release);
        let mut scratch_words: Vec<i32> = Vec::new();

        while self.ib_enable && !self.interrupt.load(Ordering::Acquire) {
            while let Some(cb) = self.command_buffer_queue.pop() {
                let key = Arc::as_ptr(&cb.processor).cast::<()>() as usize;
                if let Some(bc) = blocked.iter_mut().find(|b| b.key == key) {
                    bc.pending.push_back(cb);
                } else {
                    ready.push_back(cb);
                }
            }

            let mut made_progress = false;

            while self.ib_enable && !self.interrupt.load(Ordering::Acquire) {
                let Some(cb) = ready.pop_front() else {
                    break;
                };
                let key = Arc::as_ptr(&cb.processor).cast::<()>() as usize;
                if let Some(bc) = blocked.iter_mut().find(|b| b.key == key) {
                    bc.pending.push_back(cb);
                    continue;
                }
                match self.run_batch(cb, false, &mut ready, &mut scratch_words) {
                    RunCbOutcome::Completed => {
                        made_progress = true;
                    }
                    RunCbOutcome::Yielded { tail, advanced } => {
                        DIAG_SEM_YIELDS.fetch_add(1, Ordering::Relaxed);
                        if advanced {
                            made_progress = true;
                        }
                        let mut pending = VecDeque::new();
                        pending.push_back(tail);
                        blocked.push(BlockedChannel {
                            key,
                            blocked_since: Instant::now(),
                            pending,
                        });
                    }
                }
            }

            // Drain any new entries submitted while `ready` was executing before
            // retrying blocked channels (e.g. producer channel just arrived).
            if self.ib_enable && !self.interrupt.load(Ordering::Acquire) {
                let mut new_ready = false;
                while let Some(cb) = self.command_buffer_queue.pop() {
                    let key = Arc::as_ptr(&cb.processor).cast::<()>() as usize;
                    if let Some(bc) = blocked.iter_mut().find(|b| b.key == key) {
                        bc.pending.push_back(cb);
                    } else {
                        ready.push_back(cb);
                        new_ready = true;
                    }
                }
                if new_ready {
                    progressed |= made_progress;
                    continue;
                }
            }

            // Retry blocked channels whenever another channel progressed, or
            // force progress past a deadlocked semaphore after 50 ms.
            if !blocked.is_empty() && self.ib_enable && !self.interrupt.load(Ordering::Acquire) {
                let now = Instant::now();
                let mut idx = 0;
                while idx < blocked.len()
                    && self.ib_enable
                    && !self.interrupt.load(Ordering::Acquire)
                {
                    // Trying to resume would switch channels for nothing.
                    if blocked[idx]
                        .pending
                        .front()
                        .is_some_and(|cb| cb.processor.is_waiting_on_syncpoint())
                    {
                        idx += 1;
                        continue;
                    }
                    let force_step = !made_progress
                        && self.command_buffer_queue.is_empty()
                        && now.saturating_duration_since(blocked[idx].blocked_since)
                            >= Duration::from_millis(50);
                    if force_step {
                        DIAG_SEM_FORCE_STEPS.fetch_add(1, Ordering::Relaxed);
                    }
                    let Some(front) = blocked[idx].pending.pop_front() else {
                        blocked.remove(idx);
                        continue;
                    };
                    match self.run_batch(
                        front,
                        force_step,
                        &mut blocked[idx].pending,
                        &mut scratch_words,
                    ) {
                        RunCbOutcome::Completed => {
                            made_progress = true;
                            let bc = blocked.remove(idx);
                            for rest in bc.pending {
                                ready.push_back(rest);
                            }
                        }
                        RunCbOutcome::Yielded { tail, advanced } => {
                            blocked[idx].pending.push_front(tail);
                            if advanced {
                                blocked[idx].blocked_since = Instant::now();
                                made_progress = true;
                            }
                            idx += 1;
                        }
                    }
                }
            }

            progressed |= made_progress;
            if !made_progress && ready.is_empty() && self.command_buffer_queue.is_empty() {
                break;
            }
        }

        self.has_ready.store(!ready.is_empty(), Ordering::Release);
        *self.pending_ready.lock() = ready;
        self.has_blocked
            .store(!blocked.is_empty(), Ordering::Release);
        *self.blocked_channels.lock() = blocked;
        self.interrupt.store(false, Ordering::Release);
        progressed
    }

    /// Sets the number of command buffer flushes to skip.
    ///
    /// Used by macro HLE to avoid flushing parameter buffers written by GPU
    /// shaders, improving performance.
    pub fn set_flush_skips(&self, count: i32) {
        self.flush_skips.store(count, Ordering::Release);
    }

    /// Interrupts the dispatch loop, causing it to return early.
    pub fn interrupt(&self) {
        self.interrupt.store(true, Ordering::Release);
        self.signal_new_entries();
    }

    /// Clears a pending interrupt flag (used after waking from
    /// [`wait_for_commands`](Self::wait_for_commands) when no FIFO entries were queued).
    pub fn clear_interrupt(&self) {
        self.interrupt.store(false, Ordering::Release);
    }
}

impl Default for GPFifoDevice {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::memory_manager::PhysicalMemoryOps;
    use std::sync::atomic::AtomicU32;

    /// Dummy physical memory for mock `MemoryManager`.
    struct DummyPhysicalMem;

    impl PhysicalMemoryOps for DummyPhysicalMem {
        fn read(&self, _pa: u64, data: &mut [u8]) {
            data.fill(0);
        }
        fn read_tracked(&self, _pa: u64, data: &mut [u8]) {
            data.fill(0);
        }
        fn get_span(&self, _pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
            vec![0; size]
        }
        fn write(&self, _pa: u64, _data: &[u8]) {}
        fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
        fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
        fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
            false
        }
        fn is_mapped(&self, _pa: u64) -> bool {
            true
        }
    }

    /// Mock processor that records calls.
    struct MockProcessor {
        process_count: AtomicU32,
        force_dirty_count: AtomicU32,
        mm: MemoryManager,
    }

    impl MockProcessor {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                process_count: AtomicU32::new(0),
                force_dirty_count: AtomicU32::new(0),
                mm: MemoryManager::new(Box::new(DummyPhysicalMem)),
            })
        }
    }

    impl FifoProcessor for MockProcessor {
        fn memory_manager(&self) -> &MemoryManager {
            &self.mm
        }

        fn force_all_dirty(&self) {
            self.force_dirty_count.fetch_add(1, Ordering::SeqCst);
        }

        fn process(&self, _base_gpu_va: u64, _command_buffer: &[i32]) {
            self.process_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn new_device_has_empty_queue() {
        let dev = GPFifoDevice::new();
        assert!(!dev.wait_for_commands());
    }

    #[test]
    fn push_host_command_buffer_and_dispatch() {
        let dev = GPFifoDevice::new();
        let proc = MockProcessor::new();

        dev.push_host_command_buffer(proc.clone(), vec![1, 2, 3]);
        assert!(dev.wait_for_commands());

        dev.dispatch_calls(&|| false);

        assert_eq!(proc.process_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn channel_switch_forces_dirty() {
        let dev = GPFifoDevice::new();
        let proc_a = MockProcessor::new();
        let proc_b = MockProcessor::new();

        dev.push_host_command_buffer(proc_a.clone(), vec![1]);
        dev.push_host_command_buffer(proc_b.clone(), vec![2]);
        dev.push_host_command_buffer(proc_a.clone(), vec![3]);

        dev.dispatch_calls(&|| false);

        // First entry: always dirty (no previous).
        // Second entry: different processor -> dirty.
        // Third entry: different processor again -> dirty.
        assert_eq!(proc_a.force_dirty_count.load(Ordering::SeqCst), 2);
        assert_eq!(proc_b.force_dirty_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn same_processor_no_extra_dirty() {
        let dev = GPFifoDevice::new();
        let proc = MockProcessor::new();

        dev.push_host_command_buffer(proc.clone(), vec![1]);
        dev.push_host_command_buffer(proc.clone(), vec![2]);

        dev.dispatch_calls(&|| false);

        // Only first entry triggers dirty.
        assert_eq!(proc.force_dirty_count.load(Ordering::SeqCst), 1);
        assert_eq!(proc.process_count.load(Ordering::SeqCst), 2);
    }

    /// Processor that opens sessions of its own, blocks on `-1` words until
    /// released, and interrupts the device on `-2`.
    struct SessionProcessor {
        device: std::sync::Weak<GPFifoDevice>,
        log: Mutex<Vec<String>>,
        released: AtomicBool,
        waiting: AtomicBool,
        submissions: AtomicU32,
        mm: MemoryManager,
    }

    impl SessionProcessor {
        fn new(device: &Arc<GPFifoDevice>) -> Arc<Self> {
            Arc::new(Self {
                device: Arc::downgrade(device),
                log: Mutex::new(Vec::new()),
                released: AtomicBool::new(false),
                waiting: AtomicBool::new(false),
                submissions: AtomicU32::new(0),
                mm: MemoryManager::new(Box::new(DummyPhysicalMem)),
            })
        }

        fn log(&self, entry: String) {
            self.log.lock().push(entry);
        }
    }

    impl FifoSession for SessionProcessor {
        fn process_yieldable(
            &self,
            _base_gpu_va: u64,
            command_buffer: &[i32],
            _force_first_sem: bool,
        ) -> Option<usize> {
            for (i, &word) in command_buffer.iter().enumerate() {
                match word {
                    -1 if !self.released.load(Ordering::SeqCst) => {
                        self.waiting.store(true, Ordering::SeqCst);
                        self.log("yield".into());
                        return Some(i);
                    }
                    -2 => self.device.upgrade().unwrap().interrupt(),
                    _ => self.log(word.to_string()),
                }
            }
            None
        }

        fn begin_submission(&self) {
            self.submissions.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl FifoProcessor for SessionProcessor {
        fn memory_manager(&self) -> &MemoryManager {
            &self.mm
        }
        fn force_all_dirty(&self) {
            self.log("dirty".into());
        }
        fn process(&self, _base_gpu_va: u64, _command_buffer: &[i32]) {
            unreachable!("processed through sessions");
        }
        fn with_session(&self, run: &mut dyn FnMut(&dyn FifoSession)) {
            self.log("open".into());
            run(self);
            self.log("close".into());
        }
        fn is_waiting_on_syncpoint(&self) -> bool {
            self.waiting.load(Ordering::SeqCst) && !self.released.load(Ordering::SeqCst)
        }
    }

    #[test]
    fn consecutive_entries_share_a_session() {
        let dev = Arc::new(GPFifoDevice::new());
        let proc = SessionProcessor::new(&dev);
        let other = MockProcessor::new();

        dev.push_host_command_buffer(proc.clone(), vec![1]);
        dev.push_host_command_buffer(proc.clone(), vec![2]);
        dev.push_host_command_buffer(other.clone(), vec![0]);
        dev.push_host_command_buffer(proc.clone(), vec![3]);
        dev.dispatch_calls(&|| false);

        assert_eq!(
            *proc.log.lock(),
            [
                "dirty", "open", "1", "2", "close", "dirty", "open", "3", "close"
            ]
        );
        assert_eq!(other.process_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn only_the_first_entry_begins_a_submission() {
        let dev = Arc::new(GPFifoDevice::new());
        let proc = SessionProcessor::new(&dev);

        dev.push_entries(proc.clone(), &[0, 0, 0]);
        dev.dispatch_calls(&|| false);
        assert_eq!(proc.submissions.load(Ordering::SeqCst), 1);

        dev.push_entries(proc.clone(), &[0]);
        // Resuming a yielded entry does not begin it again.
        dev.push_host_command_buffer(proc.clone(), vec![1, -1, 2]);
        dev.dispatch_calls(&|| false);
        proc.released.store(true, Ordering::SeqCst);
        dev.dispatch_calls(&|| false);
        assert_eq!(proc.submissions.load(Ordering::SeqCst), 3);
    }

    /// Entries of any size have to come out exact, no matter what a previous one
    /// left behind in the shared scratch buffer.
    #[test]
    fn lazily_read_words_do_not_leak_between_entries() {
        /// Every word holds its own address.
        struct AddressMem;

        impl PhysicalMemoryOps for AddressMem {
            fn read(&self, pa: u64, data: &mut [u8]) {
                for (i, word) in data.chunks_mut(4).enumerate() {
                    word.copy_from_slice(&(pa as u32 + i as u32 * 4).to_le_bytes());
                }
            }
            fn read_tracked(&self, pa: u64, data: &mut [u8]) {
                self.read(pa, data);
            }
            fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut data = vec![0; size];
                self.read(pa, &mut data);
                data
            }
            fn write(&self, _pa: u64, _data: &[u8]) {}
            fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
            fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
            fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
                false
            }
            fn is_mapped(&self, _pa: u64) -> bool {
                true
            }
        }

        let mm = MemoryManager::new(Box::new(AddressMem));
        mm.map(0x1_0000, 0x1000, 0x1000, crate::memory::PteKind::Pitch);

        let mut scratch = Vec::new();
        for (address, count) in [(0x1000, 5), (0x1100, 2), (0x1200, 0), (0x1300, 7)] {
            let words = CommandBuffer::read_words_into(&mm, address, count, false, &mut scratch);
            let expected: Vec<i32> = (0..count as i32)
                .map(|i| address as i32 + 0xF000 + i * 4)
                .collect();
            assert_eq!(words, expected, "{count} words at {address:#x}");
        }
        assert_eq!(scratch.len(), 7);
    }

    #[test]
    fn channel_waiting_on_syncpoint_is_left_alone_until_reached() {
        let dev = Arc::new(GPFifoDevice::new());
        let proc = SessionProcessor::new(&dev);
        let other = MockProcessor::new();

        dev.push_host_command_buffer(proc.clone(), vec![1, -1, 2]);
        dev.push_host_command_buffer(proc.clone(), vec![3]);
        dev.push_host_command_buffer(other.clone(), vec![0]);
        assert!(dev.dispatch_calls(&|| false));
        assert_eq!(
            other.process_count.load(Ordering::SeqCst),
            1,
            "other channels keep running"
        );
        assert!(
            !dev.dispatch_calls(&|| false),
            "a channel that stays blocked is no progress"
        );
        assert_eq!(*proc.log.lock(), ["dirty", "open", "1", "yield", "close"]);

        proc.released.store(true, Ordering::SeqCst);
        assert!(dev.dispatch_calls(&|| false));
        assert_eq!(
            proc.log.lock()[5..],
            ["dirty", "open", "-1", "2", "3", "close"]
        );
    }

    #[test]
    fn interrupt_stops_batch_without_losing_entries() {
        let dev = Arc::new(GPFifoDevice::new());
        let proc = SessionProcessor::new(&dev);
        dev.push_host_command_buffer(proc.clone(), vec![1, -2]);
        dev.push_host_command_buffer(proc.clone(), vec![2]);

        dev.dispatch_calls(&|| false);
        assert_eq!(*proc.log.lock(), ["dirty", "open", "1", "close"]);
        dev.dispatch_calls(&|| false);
        assert_eq!(proc.log.lock()[4..], ["open", "2", "close"]);
    }

    #[test]
    fn interrupt_stops_dispatch() {
        let dev = GPFifoDevice::new();
        let proc = MockProcessor::new();

        dev.push_host_command_buffer(proc.clone(), vec![1]);
        dev.push_host_command_buffer(proc.clone(), vec![2]);
        dev.push_host_command_buffer(proc.clone(), vec![3]);

        // Interrupt before dispatch.
        dev.interrupt();
        assert!(!dev.dispatch_calls(&|| false));

        // No commands processed (interrupt flag checked before each dequeue).
        assert_eq!(proc.process_count.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn flush_skips_work() {
        let dev = GPFifoDevice::new();
        dev.set_flush_skips(2);

        let proc = MockProcessor::new();
        dev.push_host_command_buffer(proc.clone(), vec![1]);
        dev.push_host_command_buffer(proc.clone(), vec![2]);
        dev.push_host_command_buffer(proc.clone(), vec![3]);

        dev.dispatch_calls(&|| false);

        // All 3 processed, flush_skips decremented to 0.
        assert_eq!(proc.process_count.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn deferred_actions_run_first() {
        let dev = GPFifoDevice::new();
        let ran = Arc::new(AtomicBool::new(false));
        let ran_clone = ran.clone();

        let progressed = dev.dispatch_calls(&move || {
            ran_clone.store(true, Ordering::SeqCst);
            true
        });

        assert!(ran.load(Ordering::SeqCst));
        assert!(progressed, "deferred actions may have issued commands");
    }

    #[test]
    fn signal_wakes_waiter() {
        let dev = Arc::new(GPFifoDevice::new());
        let dev2 = dev.clone();
        let proc = MockProcessor::new();

        // Push entry first so the queue is non-empty, then verify
        // signal_new_entries wakes a blocked wait_for_commands.
        let ready = Arc::new(AtomicBool::new(false));
        let ready2 = ready.clone();

        let start = Instant::now();
        let handle = std::thread::spawn(move || {
            // Signal we're ready, then wait with a generous timeout so heavy
            // parallel test load cannot outpace the 8 ms production poll slice.
            ready2.store(true, Ordering::SeqCst);
            dev2.wait_for_commands_timeout(Duration::from_secs(2))
        });

        // Wait for thread to start.
        while !ready.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        // Small delay to let it enter wait_for_commands_timeout.
        std::thread::sleep(Duration::from_millis(5));

        // Push entry and signal.
        dev.push_host_command_buffer(proc, vec![42]);
        dev.signal_new_entries();

        let has_commands = handle.join().unwrap();
        assert!(has_commands);
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "signal_new_entries did not wake the waiting thread promptly"
        );
    }
}
