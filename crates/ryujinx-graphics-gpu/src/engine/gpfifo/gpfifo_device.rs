// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU FIFO command buffer device.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.GPFifo.GPFifoDevice`.
//!
//! The FIFO device manages a concurrent queue of command buffers submitted
//! by GPU channels.  The main GPU thread calls `GPFifoDevice::dispatch_calls`
//! in a loop to drain the queue and process commands.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use crossbeam::queue::{ArrayQueue, SegQueue};
use parking_lot::{Condvar, Mutex, RwLock};

use super::gpfifo_class::SemaphoreWait;
use super::{Entry1Sync, GpEntry};
use crate::engine::guest_write_journal::SubmissionSerial;
use crate::memory::MemoryManager;

// ---------------------------------------------------------------------------
// Command buffer types
// ---------------------------------------------------------------------------

/// Whether a command buffer was prefetched into host memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommandBufferType {
    /// Words were eagerly copied into [`PrefetchWords`].
    Prefetch,
    /// Words are fetched lazily from GPU memory on dispatch.
    NoPrefetch,
    /// There are none, but all entries of the channel with this processor id were
    /// queued before, see [`GPFifoDevice::retire_processor`].
    Retire(u16),
}

/// [`CommandBuffer::processor_id`] of an entry that is not for any channel to run.
const NO_PROCESSOR: u16 = u16::MAX;

/// Most words that a queued entry holds without a buffer of its own, which is
/// enough for fences, semaphores and small kicks.
const INLINE_PREFETCH_WORDS: usize = 16;
/// Buffers kept for the words of later entries.
const PREFETCH_POOL_BUFFERS: usize = 64;
/// Largest capacity of a buffer that is kept, in words.
const PREFETCH_POOL_MAX_WORDS: usize = 4096;

/// Buffers of executed entries, to be used again for new ones.
type PrefetchPool = ArrayQueue<Vec<i32>>;

/// Command words in host memory.
enum PrefetchWords {
    /// Up to [`INLINE_PREFETCH_WORDS`] words, the first `len` of `buf`.
    Inline {
        buf: [i32; INLINE_PREFETCH_WORDS],
        len: u8,
    },
    /// Any number of words, in a buffer that goes to the [`PrefetchPool`] later.
    Heap(Vec<i32>),
}

impl PrefetchWords {
    /// Returns `count` zeros to be overwritten.
    fn zeroed(count: usize, pool: &PrefetchPool) -> Self {
        if count <= INLINE_PREFETCH_WORDS {
            return Self::Inline {
                buf: [0; INLINE_PREFETCH_WORDS],
                len: count as u8,
            };
        }
        let mut buffer = Self::empty_buffer(count, pool);
        buffer.resize(count, 0);
        Self::Heap(buffer)
    }

    /// Returns a copy of `words`.
    fn copy_of(words: &[i32], pool: &PrefetchPool) -> Self {
        if words.len() <= INLINE_PREFETCH_WORDS {
            let mut buf = [0; INLINE_PREFETCH_WORDS];
            buf[..words.len()].copy_from_slice(words);
            return Self::Inline {
                buf,
                len: words.len() as u8,
            };
        }
        let mut buffer = Self::empty_buffer(words.len(), pool);
        buffer.extend_from_slice(words);
        Self::Heap(buffer)
    }

    /// Returns a bit-reinterpreted copy of `u32` command words (stored inline
    /// with zero heap allocation when `words.len() <= INLINE_PREFETCH_WORDS`).
    fn copy_of_u32(words: &[u32], pool: &PrefetchPool) -> Self {
        if words.len() <= INLINE_PREFETCH_WORDS {
            let mut buf = [0i32; INLINE_PREFETCH_WORDS];
            for (dst, &src) in buf.iter_mut().zip(words.iter()) {
                *dst = i32::from_ne_bytes(src.to_ne_bytes());
            }
            return Self::Inline {
                buf,
                len: words.len() as u8,
            };
        }
        let mut buffer = Self::empty_buffer(words.len(), pool);
        buffer.extend(words.iter().map(|&w| i32::from_ne_bytes(w.to_ne_bytes())));
        Self::Heap(buffer)
    }

    /// Returns an empty buffer with room for `count` words, a recycled one if possible.
    fn empty_buffer(count: usize, pool: &PrefetchPool) -> Vec<i32> {
        if count > PREFETCH_POOL_MAX_WORDS {
            // It would not get back into the pool, so do not take one out either.
            return Vec::with_capacity(count);
        }
        let mut buffer = pool.pop().unwrap_or_default();
        buffer.clear();
        if buffer.capacity() < count {
            // Leaves some room for the next entry, but never too much for the pool.
            buffer.reserve_exact(count.next_power_of_two());
        }
        buffer
    }

    fn as_slice(&self) -> &[i32] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(words) => words,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [i32] {
        match self {
            Self::Inline { buf, len } => &mut buf[..usize::from(*len)],
            Self::Heap(words) => words,
        }
    }

    /// Returns the words from `start` on.
    fn into_tail(self, start: usize, pool: &PrefetchPool) -> Self {
        match self {
            Self::Heap(mut words) if words.len() > start + INLINE_PREFETCH_WORDS => {
                words.drain(..start);
                Self::Heap(words)
            }
            words => {
                let tail = Self::copy_of(&words.as_slice()[start..], pool);
                words.recycle(pool);
                tail
            }
        }
    }

    /// Lets later entries use the buffer, if there is one that is worth keeping and
    /// `pool` is not full.
    fn recycle(self, pool: &PrefetchPool) {
        if let Self::Heap(buffer) = self {
            if (INLINE_PREFETCH_WORDS + 1..=PREFETCH_POOL_MAX_WORDS).contains(&buffer.capacity()) {
                // Frees the buffer if there are enough of them already.
                drop(pool.push(buffer));
            }
        }
    }
}

/// A command buffer entry in the FIFO queue.
///
/// Each entry is tagged with the processor that should handle it and
/// optionally carries pre-fetched command words.
struct CommandBuffer {
    /// Interned index into `GPFifoDevice::processors` for the owning channel
    /// (avoids cloning/dropping `Arc<dyn FifoProcessor>` on every FIFO entry).
    processor_id: u16,
    /// Whether the words are pre-fetched.
    cb_type: CommandBufferType,
    /// Pre-fetched words (populated for [`CommandBufferType::Prefetch`]).
    words: Option<PrefetchWords>,
    /// GPU virtual address of the entry.
    entry_address: u64,
    /// Number of 32-bit words in the entry.
    entry_count: u32,
    /// The submission that this is the first entry of, if any.
    starts_submission: Option<SubmissionSerial>,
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
        Self::read_words(mm, address, flush, words);
        words
    }

    /// Fills `words` with command words from GPU memory.
    fn read_words(mm: &MemoryManager, address: u64, flush: bool, words: &mut [i32]) {
        // SAFETY: `words` are initialized `i32`s, which any bytes are valid for.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), size_of_val(words))
        };
        mm.read_bytes_into(address, bytes, flush);
        #[cfg(target_endian = "big")]
        for w in words.iter_mut() {
            *w = i32::from_le(*w);
        }
    }

    /// Eagerly fetches command words into host memory.
    fn prefetch(&mut self, mm: &MemoryManager, pool: &PrefetchPool) {
        let mut words = PrefetchWords::zeroed(self.entry_count as usize, pool);
        Self::read_words(mm, self.entry_address, true, words.as_mut_slice());
        self.words = Some(words);
    }
}

// ---------------------------------------------------------------------------
// Submissions
// ---------------------------------------------------------------------------

/// What a thread has pushed of a submission so far.
///
/// The guest submits its entries with a single call, which may push a wait ahead of them,
/// and the increment of a syncpoint behind them. Everything the guest wrote for those was
/// there before the first of them was pushed, so that one starts the submission. If the
/// others did as well, all buffers would be searched again for nothing.
struct OpenSubmission {
    /// Interned index of the owning channel processor in `GPFifoDevice::processors`.
    processor_id: u16,
    /// Whose submission it is. Keeps the address from being used for another one.
    processor: Weak<dyn FifoProcessor>,
    /// Whether its entries were pushed already, so that all that may follow is a single
    /// host command buffer.
    has_entries: bool,
}

thread_local! {
    /// The submission that this thread is in the middle of, up to
    /// [`GPFifoDevice::signal_new_entries`].
    static OPEN_SUBMISSION: RefCell<Option<OpenSubmission>> = const { RefCell::new(None) };
}

impl OpenSubmission {
    /// Takes the submission that this thread is in the middle of, if it is for `processor`.
    fn take(processor: &Arc<dyn FifoProcessor>) -> Option<Self> {
        OPEN_SUBMISSION
            .take()
            .filter(|open| std::ptr::addr_eq(open.processor.as_ptr(), Arc::as_ptr(processor)))
    }

    /// Takes the submission that this thread is in the middle of, if it is for
    /// `processor_id` and that processor is still alive.
    fn take_by_id(processor_id: u16) -> Option<Self> {
        OPEN_SUBMISSION
            .take()
            .filter(|open| open.processor_id == processor_id && open.processor.strong_count() > 0)
    }

    /// Has this thread be in the middle of a submission for `processor`.
    fn put(processor_id: u16, processor: &Arc<dyn FifoProcessor>, has_entries: bool) {
        OPEN_SUBMISSION.set(Some(Self {
            processor_id,
            processor: Arc::downgrade(processor),
            has_entries,
        }));
    }
}

// ---------------------------------------------------------------------------
// Processor trait
// ---------------------------------------------------------------------------

/// Result of the non-closure first phase of subchannel-0 entry advance
/// ([`FifoEntryFeed::try_advance_sub0_step`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sub0AdvanceStep {
    /// Queue cannot advance inside subchannel 0.
    Stop,
    /// Already advanced to the next entry (prefetched, `skip_flush`, or
    /// `flush_skips > 0`).
    Advanced,
    /// Already advanced to the next lazy entry on one of the caller's
    /// pre-validated 4 KiB pushbuffer pages (`0` or `1`), copying words
    /// directly from its linear-DRAM host page pointer in one call.
    AdvancedSamePage(u8),
    /// Next entry is lazy and requires clean-range verification over
    /// `[entry_address, entry_address + entry_count * 4)` before calling
    /// [`FifoEntryFeed::commit_advance_sub0_lazy`].
    NeedsCleanCheck {
        /// GPU virtual address of the next lazy entry.
        entry_address: u64,
        /// Number of 32-bit words in the next lazy entry.
        entry_count: u32,
    },
}

/// Number of caller-validated 8×2-way set-associative clean pushbuffer pages
/// accepted by [`FifoEntryFeed::try_advance_sub0_step_same_page`]
/// (indexed by `(((va_page >> 12) as usize) & 7) << 1`).
pub(crate) const BURST_PB_CLEAN_PAGES: usize = 16;

/// Stateful cursor over consecutive same-channel command buffers inside
/// `GPFifoDevice::run_batch`.
///
/// Enables [`FifoSession::process_batch`] and subchannel-0 bursts to stream
/// across entry boundaries without dropping engine or cache borrows.
pub trait FifoEntryFeed {
    /// Returns `(base_gpu_va, words)` for the currently active entry.
    fn current_words(&self) -> (u64, &[i32]);

    /// Advances from the finished current entry to the next queued entry
    /// directly inside a continuous subchannel-0 burst when safe.
    ///
    /// Checks same-channel, interrupt, urgent-blocked, batch-limit, submission
    /// boundary, `entry_count >= min_words`, and clean-pushbuffer invariants.
    /// Returns `true` if a new entry is now active (accessible via
    /// [`Self::current_words`]), or `false` (leaving the queue untouched)
    /// if the burst must exit to the outer processor loop.
    fn try_advance_sub0(
        &mut self,
        skip_flush: bool,
        min_words: usize,
        is_clean: &mut dyn FnMut(u64, usize) -> bool,
    ) -> bool;

    /// Like [`Self::try_advance_sub0`], accepting a pre-translated physical page
    /// address from `check_clean`.
    ///
    /// `check_clean` returns `None` if unclean, `Some(PTE_UNMAPPED)` if clean
    /// without a cached single-page physical address, or `Some(pa_page)` if
    /// already translated so lazy pushbuffer reads can skip re-probing.
    fn try_advance_sub0_with_pa(
        &mut self,
        skip_flush: bool,
        min_words: usize,
        check_clean: &mut dyn FnMut(u64, usize) -> Option<u64>,
    ) -> bool {
        let mut is_clean = |va: u64, byte_len: usize| check_clean(va, byte_len).is_some();
        self.try_advance_sub0(skip_flush, min_words, &mut is_clean)
    }

    /// Non-closure first phase of subchannel-0 advance.
    ///
    /// Validates queue/batch invariants and either stops, completes immediately
    /// (prefetched / `skip_flush` / `flush_skips > 0`), or returns
    /// [`Sub0AdvanceStep::NeedsCleanCheck`] so the caller can run its
    /// clean-page check fully inlined without `&mut dyn FnMut` dispatch.
    fn try_advance_sub0_step(&mut self, skip_flush: bool, min_words: usize) -> Sub0AdvanceStep {
        let _ = (skip_flush, min_words);
        Sub0AdvanceStep::Stop
    }

    /// Combined fast-path subchannel-0 advance using a caller-validated
    /// 16-entry (8×2-way direct-mapped by `(va_page >> 12) & 7`) set of clean
    /// pushbuffer pages `[(va_page, host_page_ptr); BURST_PB_CLEAN_PAGES]`.
    ///
    /// If the next queued lazy entry fits completely within any validated
    /// 4 KiB page (`host_page_ptr != 0`), is 4-byte aligned, and all
    /// queue/interrupt/urgent/batch guards pass, copies its words directly from
    /// that page's `host_page_ptr` (coalescing consecutive contiguous same-page
    /// micro-entries up to 1024 words) and returns [`Sub0AdvanceStep::AdvancedSamePage`]
    /// with the matched index (`0..16`) in one call; otherwise behaves like
    /// [`Self::try_advance_sub0_step`].
    fn try_advance_sub0_step_same_page(
        &mut self,
        skip_flush: bool,
        min_words: usize,
        cached_pages: &[(u64, usize); BURST_PB_CLEAN_PAGES],
    ) -> Sub0AdvanceStep {
        let _ = cached_pages;
        self.try_advance_sub0_step(skip_flush, min_words)
    }

    /// Fused small (`1..=5` words) split indirect-draw stitch
    /// (`DrawElementsIndirect` = 5, `DrawArraysIndirect`/`AmpereDrawArraysIndirect` = 4,
    /// `AmpereDrawMeshTasksIndirect` = 2): when the next queued entry is a
    /// same-processor entry of exactly `exact_count` words without
    /// `starts_submission`, pops it in place, writes its `exact_count` words
    /// into `out[..exact_count]`, and returns its `entry_address` so the caller
    /// executes the indirect draw inline and performs a single `AdvanceEnd`
    /// straight into the following entry.
    ///
    /// `CommandBufferType::NoPrefetch` entries are accepted because the caller
    /// already finished Entry N and flushed staged UBOs, and this never
    /// coalesces past Entry N+1. Returns `None` without mutating the queue if
    /// any guard fails.
    fn peek_and_pop_split_words_small(
        &mut self,
        exact_count: usize,
        out: &mut [i32; 5],
    ) -> Option<u64> {
        let _ = (exact_count, out);
        None
    }

    /// Convenience 5-word wrapper around [`Self::peek_and_pop_split_words_small`].
    fn peek_and_pop_split_words_5(&mut self) -> Option<(u64, [i32; 5])> {
        let mut out = [0i32; 5];
        self.peek_and_pop_split_words_small(5, &mut out)
            .map(|addr| (addr, out))
    }

    /// Commits a lazy entry returned as [`Sub0AdvanceStep::NeedsCleanCheck`].
    ///
    /// Reads its words using pre-validated `(known_pa_page, known_host_page_ptr)`
    /// (`PTE_UNMAPPED` / `0` when unavailable). When `whole_page_clean` is
    /// `true` and `known_host_page_ptr != 0`, consecutive contiguous same-page
    /// `Prefetch` micro-entries are coalesced into one read (recording
    /// `coalesced_tails` for semaphore-yield restoration).
    fn commit_advance_sub0_lazy(
        &mut self,
        known_pa_page: u64,
        known_host_page_ptr: usize,
        whole_page_clean: bool,
    ) {
        let _ = (known_pa_page, known_host_page_ptr, whole_page_clean);
    }

    /// Commits a 2-page lazy entry returned as [`Sub0AdvanceStep::NeedsCleanCheck`].
    ///
    /// Reads its words using pre-validated
    /// `(known_pa0, known_host0, known_pa1, known_host1)` (`PTE_UNMAPPED` / `0`
    /// when unavailable).
    fn commit_advance_sub0_lazy_two_page(
        &mut self,
        known_pa0: u64,
        known_host0: usize,
        known_pa1: u64,
        known_host1: usize,
    ) {
        let _ = (known_pa1, known_host1);
        self.commit_advance_sub0_lazy(known_pa0, known_host0, false);
    }

    /// Commits a multi-page (`3..=16` pages) lazy entry returned as
    /// [`Sub0AdvanceStep::NeedsCleanCheck`].
    ///
    /// When `host_pages` holds one non-zero linear-DRAM backing page pointer
    /// per spanned 4 KiB page, copies directly from those backing pages (in a
    /// single contiguous span when `contiguous` is `true`, or page-by-page
    /// otherwise) without re-walking GPU page tables.
    fn commit_advance_sub0_lazy_multi_page(&mut self, host_pages: &[usize], contiguous: bool) {
        let _ = (host_pages, contiguous);
        self.commit_advance_sub0_lazy(crate::memory::PTE_UNMAPPED, 0, false);
    }

    /// Commits a large (`> 16` pages) lazy entry returned as
    /// [`Sub0AdvanceStep::NeedsCleanCheck`] whose entire span maps to one
    /// contiguous linear-DRAM backing region starting at `host_base`
    /// (already offset-adjusted to `entry_address`), copying in a single linear
    /// pass without a second GPU page-table translation.
    fn commit_advance_sub0_lazy_contiguous_span(&mut self, host_base: usize) {
        let _ = host_base;
        self.commit_advance_sub0_lazy(crate::memory::PTE_UNMAPPED, 0, false);
    }

    /// Finishes the current entry (`yield_at == None` for completed;
    /// `yield_at == Some(idx)` for yielded at word `idx`) and advances to
    /// the next queued entry in the batch if one should run next.
    ///
    /// Returns `Some((base_gpu_va, force_first_sem))` when a new active entry
    /// is loaded, or `None` when the batch is complete or yielded.
    fn finish_and_next(
        &mut self,
        yield_at: Option<usize>,
        on_submission: &mut dyn FnMut(SubmissionSerial),
        on_release_shared: &mut dyn FnMut(),
        try_clean_read: &mut dyn FnMut(u64, usize) -> bool,
    ) -> Option<(u64, bool)>;
}

/// Processes command buffers of one channel in a row.
///
/// Handed out by [`FifoProcessor::with_session`], so that the channel only has to
/// lock its state once for all of them.
pub trait FifoSession {
    /// See [`FifoProcessor::process_yieldable`].
    ///
    /// May also yield after a semaphore release that a blocked channel waits for,
    /// see [`YieldReason`].
    fn process_yieldable(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        force_first_sem: bool,
    ) -> Option<usize>;

    /// Processes a batch of consecutive same-channel command buffers supplied
    /// by `feed`. Default implementation delegates each entry to
    /// [`Self::process_yieldable`].
    fn process_batch(&self, feed: &mut dyn FifoEntryFeed) {
        let mut on_sub = |submission| self.begin_submission(submission);
        let mut on_rel = || self.release_shared();
        let mut clean = |_va: u64, _bytes: usize| false;
        let mut yield_at = None;
        while let Some((base_gpu_va, force_first_sem)) =
            feed.finish_and_next(yield_at, &mut on_sub, &mut on_rel, &mut clean)
        {
            let (_, words) = feed.current_words();
            yield_at = self.process_yieldable(base_gpu_va, words, force_first_sem);
        }
    }

    /// Called ahead of the first command buffer of every submission.
    fn begin_submission(&self, _submission: SubmissionSerial) {}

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

    /// Called after a command buffer panicked, which may have left a method without
    /// the rest of its arguments. The next one would be taken for those.
    fn recover(&self) {}
}

/// Calls `run`, and returns `None` if it panicked.
///
/// The GPU thread executes what the guest wrote. A panic may cost some of that, but
/// without the thread, no syncpoint would ever advance again. Can not do anything if
/// the build aborts on panics.
pub fn contain_panic<T>(what: &str, run: impl FnOnce() -> T) -> Option<T> {
    static PANICS: AtomicU64 = AtomicU64::new(0);

    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(value) => Some(value),
        Err(payload) => {
            let panics = PANICS.fetch_add(1, Ordering::Relaxed) + 1;
            if panics.is_power_of_two() {
                let reason = payload
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| payload.downcast_ref::<&str>().copied())
                    .unwrap_or("unknown");
                tracing::error!(panics, reason, "GPU: {what} panicked");
            }
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Semaphore hand-off
// ---------------------------------------------------------------------------

/// Why a channel yielded, see [`report_yield`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YieldReason {
    /// It is blocked on a semaphore acquire.
    Blocked(SemaphoreWait),
    /// It is not blocked, but released what a blocked channel acquires.
    Released,
}

/// Channels blocked on a semaphore, and what they wait for.
type SemaphoreWaiters = Vec<(Arc<dyn FifoProcessor>, SemaphoreWait)>;

// Command buffers are processed on the thread that dispatches them, so this gets
// from the device to the command processor and back without going through the
// channel in between.
thread_local! {
    /// Reason of the last yield, until the device picks it up.
    static YIELD_REASON: Cell<Option<YieldReason>> = const { Cell::new(None) };
    /// Channels that are blocked on a semaphore while another one runs.
    static SEMAPHORE_WAITERS: RefCell<SemaphoreWaiters> = const { RefCell::new(Vec::new()) };
}

/// Tells the FIFO device why [`FifoSession::process_yieldable`] is about to yield.
///
/// Not needed for a syncpoint wait, see [`FifoProcessor::is_waiting_on_syncpoint`].
pub fn report_yield(reason: YieldReason) {
    YIELD_REASON.set(Some(reason));
}

/// Whether a blocked channel could get past its semaphore acquire right now.
///
/// The running channel should yield then, before it overwrites the semaphore.
#[must_use]
pub fn blocked_acquire_ready() -> bool {
    SEMAPHORE_WAITERS.with_borrow(|waiters| {
        waiters
            .iter()
            .any(|(processor, wait)| wait.is_satisfied(processor.memory_manager()))
    })
}

/// Makes blocked channels known to [`blocked_acquire_ready`] until dropped.
struct PublishedWaiters;

impl PublishedWaiters {
    fn new(blocked: &[BlockedChannel]) -> Self {
        SEMAPHORE_WAITERS.with_borrow_mut(|waiters| {
            waiters.clear();
            waiters.extend(blocked.iter().filter_map(|channel| {
                let wait = channel.semaphore?;
                Some((Arc::clone(&channel.processor), wait))
            }));
        });
        Self
    }
}

impl Drop for PublishedWaiters {
    fn drop(&mut self) {
        SEMAPHORE_WAITERS.with_borrow_mut(Vec::clear);
    }
}

/// How long a channel may be blocked on a semaphore without any other channel
/// progressing before it steps past it.
const SEMAPHORE_FORCE_TIMEOUT: Duration = Duration::from_millis(50);

/// How long to wait before each successive look at blocked channels while nothing
/// else happens, the last one being repeated. Zero only yields the time slice.
///
/// Nothing signals the device when a semaphore is written, and most of them are
/// within microseconds.
const BLOCKED_BACKOFF: [Duration; 4] = [
    Duration::ZERO,
    Duration::from_micros(50),
    Duration::from_micros(200),
    Duration::from_millis(1),
];

/// How long to wait after having looked at blocked channels in vain, following
/// `polls` such waits in a row.
fn blocked_backoff(polls: u32) -> Duration {
    BLOCKED_BACKOFF[(polls as usize).min(BLOCKED_BACKOFF.len() - 1)]
}

/// Per-channel queue state for a channel paused on an unsatisfied GPU semaphore
/// or syncpoint wait.
struct BlockedChannel {
    /// Interned index into `GPFifoDevice::processors`.
    processor_id: u16,
    /// Processor of the channel.
    processor: Arc<dyn FifoProcessor>,
    /// Semaphore acquire it is blocked on, if it reported one.
    semaphore: Option<SemaphoreWait>,
    /// Whether it is blocked on a syncpoint instead.
    on_syncpoint: bool,
    /// Timestamp when this channel first blocked on its current semaphore.
    blocked_since: Instant,
    /// FIFO command buffers for this channel; `pending[0]` holds the remaining
    /// unconsumed words starting at the blocked semaphore command.
    pending: VecDeque<CommandBuffer>,
}

impl BlockedChannel {
    fn new(
        tail: CommandBuffer,
        processor: Arc<dyn FifoProcessor>,
        semaphore: Option<SemaphoreWait>,
    ) -> Self {
        let mut channel = Self {
            processor_id: tail.processor_id,
            processor,
            semaphore: None,
            on_syncpoint: false,
            blocked_since: Instant::now(),
            pending: VecDeque::new(),
        };
        channel.block(tail, semaphore);
        channel
    }

    /// Notes that the channel is blocked on the first command of `tail`.
    fn block(&mut self, tail: CommandBuffer, semaphore: Option<SemaphoreWait>) {
        self.semaphore = semaphore;
        self.on_syncpoint = semaphore.is_none() && self.processor.is_waiting_on_syncpoint();
        self.pending.push_front(tail);
    }

    /// Whether to resume the channel before any other one runs its next command
    /// buffer, as the semaphore may not keep its value for longer than that.
    ///
    /// A syncpoint never goes back, so there is no hurry to switch channels.
    fn is_urgent(&self) -> bool {
        match &self.semaphore {
            Some(wait) => wait.is_satisfied(self.processor.memory_manager()),
            None => !self.on_syncpoint,
        }
    }

    /// Whether there is a point in resuming the channel, which would only switch
    /// channels for nothing otherwise. If so, returns whether it has to step past
    /// its semaphore.
    ///
    /// That is only considered if `stalled`, i.e. if no other channel can go on.
    /// The same goes for waiting until the GPU wrote the semaphore.
    fn resume(&self, stalled: bool) -> Option<bool> {
        let overdue = || stalled && self.blocked_since.elapsed() >= SEMAPHORE_FORCE_TIMEOUT;
        match &self.semaphore {
            Some(wait) => {
                let memory = self.processor.memory_manager();
                if wait.is_satisfied(memory) || (stalled && wait.is_satisfied_by_gpu_write(memory))
                {
                    Some(false)
                } else {
                    overdue().then_some(true)
                }
            }
            None if self.processor.is_waiting_on_syncpoint() => None,
            None => Some(overdue()),
        }
    }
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
    Yielded {
        tail: CommandBuffer,
        advanced: bool,
        /// Semaphore acquire it is blocked on, if it reported one.
        semaphore: Option<SemaphoreWait>,
    },
}

/// Which channels [`GPFifoDevice::resume_blocked`] considers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResumePass {
    /// Those that cannot wait for others to run their next command buffer.
    Urgent,
    /// All of them. If `stalled` is set and none can go on, semaphores are read
    /// back from the GPU, and one that is overdue is stepped past.
    All { stalled: bool },
}

/// Command buffers run before letting go of what the channel shares with others.
const MAX_BATCH_ENTRIES: usize = 4096;
/// Command words run before letting go of what the channel shares with others.
const MAX_BATCH_WORDS: usize = 32768;

/// Number of 2-way sets (2048 entries total) in the 4 KiB VA->PA translation
/// cache for lazy GPFIFO pushbuffer reads across batches.
const LAZY_PAGE_CACHE_SETS: usize = 1024;
/// Number of direct-mapped slots in the 4 KiB `pa_page -> host_page_ptr`
/// linear-DRAM backing pointer cache on [`LazyPageCache`] (48 KiB, L2-resident).
const PA_BACKING_CACHE_LEN: usize = 2048;

/// 1024-set × 2-way (2048-entry) 4 KiB GPU VA -> PA translation cache plus an
/// L0 + 2048-slot direct-mapped `pa_page -> host_page_ptr` cache persisted on
/// [`GPFifoDevice`] across `dispatch_calls` batches, invalidated on channel
/// switch (ABA-safe via [`std::sync::Weak`]) or `MemoryManager::remap_generation`.
struct LazyPageCache {
    processor: Option<std::sync::Weak<dyn FifoProcessor>>,
    last: (u64, u64, u64),
    sets: Box<[[(u64, u64, u64); 2]]>,
    pa_backing_last: (u64, u64, usize),
    pa_backing: Box<[(u64, u64, usize)]>,
}

impl LazyPageCache {
    fn new_boxed() -> Box<Self> {
        let empty = (u64::MAX, crate::memory::PTE_UNMAPPED, u64::MAX);
        let empty_backing = (u64::MAX, u64::MAX, 0usize);
        Box::new(Self {
            processor: None,
            last: empty,
            sets: vec![[empty; 2]; LAZY_PAGE_CACHE_SETS].into_boxed_slice(),
            pa_backing_last: empty_backing,
            pa_backing: vec![empty_backing; PA_BACKING_CACHE_LEN].into_boxed_slice(),
        })
    }

    #[inline]
    fn bind_processor(&mut self, processor: &Arc<dyn FifoProcessor>) {
        let same = self.processor.as_ref().is_some_and(|prev| {
            prev.strong_count() > 0
                && std::ptr::eq(
                    prev.as_ptr().cast::<()>(),
                    Arc::as_ptr(processor).cast::<()>(),
                )
        });
        if !same {
            let empty = (u64::MAX, crate::memory::PTE_UNMAPPED, u64::MAX);
            let empty_backing = (u64::MAX, u64::MAX, 0usize);
            self.processor = Some(Arc::downgrade(processor));
            self.last = empty;
            self.sets.fill([empty; 2]);
            self.pa_backing_last = empty_backing;
            self.pa_backing.fill(empty_backing);
        }
    }

    #[inline]
    const fn slot(page: u64) -> usize {
        const { assert!(LAZY_PAGE_CACHE_SETS == 1024) };
        ((page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize
    }

    #[inline]
    const fn backing_slot(pa_page: u64) -> usize {
        const { assert!(PA_BACKING_CACHE_LEN == 2048) };
        ((pa_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize
    }

    #[inline]
    fn backing_page_ptr(
        &mut self,
        backing_host: Option<(usize, usize)>,
        mm: &MemoryManager,
        pa_page: u64,
        remap_gen: u64,
    ) -> usize {
        if self.pa_backing_last.0 == pa_page && self.pa_backing_last.1 == remap_gen {
            return self.pa_backing_last.2;
        }
        let idx = Self::backing_slot(pa_page);
        let slot = &mut self.pa_backing[idx];
        if slot.0 == pa_page && slot.1 == remap_gen {
            let hit = *slot;
            self.pa_backing_last = hit;
            return hit.2;
        }
        let Some((base, backing_size)) = backing_host else {
            return 0;
        };
        if base == 0 {
            return 0;
        }
        let Some(backing_pa) = mm.physical().translate_to_backing_pa(pa_page) else {
            return 0;
        };
        if (backing_pa & 0xFFF) != 0 {
            return 0;
        }
        let Ok(offset) = usize::try_from(backing_pa) else {
            return 0;
        };
        let Some(end) = offset.checked_add(0x1000) else {
            return 0;
        };
        if end > backing_size {
            return 0;
        }
        let Some(ptr_addr) = base.checked_add(offset) else {
            return 0;
        };
        if (ptr_addr & 3) != 0 {
            return 0;
        }
        let fresh = (pa_page, remap_gen, ptr_addr);
        *slot = fresh;
        self.pa_backing_last = fresh;
        ptr_addr
    }

    #[inline]
    fn translate_page(&mut self, mm: &MemoryManager, page: u64, remap_gen: u64) -> u64 {
        if self.last.0 == page && self.last.2 == remap_gen {
            return self.last.1;
        }
        let pair = &mut self.sets[Self::slot(page)];
        if pair[0].0 == page && pair[0].2 == remap_gen {
            let hit = pair[0];
            self.last = hit;
            return hit.1;
        }
        if pair[1].0 == page && pair[1].2 == remap_gen {
            pair.swap(0, 1);
            let hit = pair[0];
            self.last = hit;
            return hit.1;
        }
        let pa = mm.translate(page);
        if pa != crate::memory::PTE_UNMAPPED {
            let pa_page = pa & !0xFFF;
            let fresh = (page, pa_page, remap_gen);
            pair[1] = pair[0];
            pair[0] = fresh;
            self.last = fresh;
            return pa_page;
        }
        crate::memory::PTE_UNMAPPED
    }
}

/// Per-batch cursor implementing [`FifoEntryFeed`] over consecutive
/// same-channel [`CommandBuffer`] entries inside [`GPFifoDevice::run_batch`].
struct BatchEntryFeed<'a> {
    device: &'a GPFifoDevice,
    processor_id: u16,
    mm: &'a MemoryManager,
    backing_host: Option<(usize, usize)>,
    queue: &'a mut VecDeque<CommandBuffer>,
    blocked: &'a [BlockedChannel],
    has_non_sem_urgent: bool,
    has_sem_blocked: bool,
    released_urgent: bool,
    scratch_words: &'a mut Vec<i32>,
    page_cache: &'a mut LazyPageCache,
    /// 64-entry direct-mapped `(va_page, remap_gen, host_page_ptr)` cache
    /// indexed by `((gpu_va >> 12) as usize) & 63` for `skip_flush == true`
    /// (`AdvanceSplit` / `peek_and_pop_split_words_5`) indirect-args entries,
    /// eliminating repeated `LazyPageCache` probes and page-table walks.
    split_pages: [(u64, u64, usize); 64],
    pending_first: Option<(CommandBuffer, bool)>,
    current: Option<CommandBuffer>,
    current_lazy_len: usize,
    /// `(word_offset, entry_address, entry_count)` of contiguous same-page
    /// `Prefetch` lazy entries coalesced into `current`. If `current` yields on
    /// a blocking semaphore before executing them, any unstarted entries are
    /// restored onto `self.queue` as lazy (`words: None`) instead of being
    /// frozen into a stale prefetched tail.
    coalesced_tails: Vec<(usize, u64, u32)>,
    entries_in_window: usize,
    words_in_window: usize,
    any_completed: bool,
    outcome: RunCbOutcome,
    pb_trace: bool,
    vdec_trace: bool,
    #[allow(dead_code)]
    avx2: bool,
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[inline]
fn has_avx2() -> bool {
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

impl<'a> BatchEntryFeed<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &'a GPFifoDevice,
        processor_id: u16,
        processor: &'a Arc<dyn FifoProcessor>,
        first: CommandBuffer,
        force_first_sem: bool,
        queue: &'a mut VecDeque<CommandBuffer>,
        blocked: &'a [BlockedChannel],
        scratch_words: &'a mut Vec<i32>,
        page_cache: &'a mut LazyPageCache,
    ) -> Self {
        static PB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let pb_trace = *PB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_GPU_PB_TRACE").is_some());
        let vdec_trace = crate::engine::vdec_trace_enabled();
        let mm = processor.memory_manager();
        let backing_host = mm.physical().backing_host_info();
        let mut has_non_sem_urgent = false;
        let mut has_sem_blocked = false;
        for channel in blocked {
            if channel.semaphore.is_some() {
                has_sem_blocked = true;
            } else if !channel.on_syncpoint {
                has_non_sem_urgent = true;
            }
        }
        page_cache.bind_processor(processor);
        Self {
            device,
            processor_id,
            mm,
            backing_host,
            queue,
            blocked,
            has_non_sem_urgent,
            has_sem_blocked,
            released_urgent: false,
            scratch_words,
            page_cache,
            split_pages: [(u64::MAX, u64::MAX, 0); 64],
            pending_first: Some((first, force_first_sem)),
            current: None,
            current_lazy_len: 0,
            coalesced_tails: Vec::new(),
            entries_in_window: 0,
            words_in_window: 0,
            any_completed: false,
            outcome: RunCbOutcome::Completed,
            pb_trace,
            vdec_trace,
            #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
            avx2: has_avx2(),
            #[cfg(not(all(target_arch = "x86_64", target_endian = "little")))]
            avx2: false,
        }
    }

    #[inline]
    fn has_urgent_blocked_now(&self) -> bool {
        self.released_urgent
            || self.has_non_sem_urgent
            || (self.has_sem_blocked && self.blocked.iter().any(BlockedChannel::is_urgent))
    }

    /// Resolves `va_page` to a validated 4 KiB linear-DRAM backing page pointer
    /// using the 64-entry direct-mapped `split_pages` cache
    /// (`((va_page >> 12) as usize) & 63`) before falling back to
    /// `LazyPageCache` / `mm.translate()`, returning `0` if unmapped or non-linear.
    #[inline]
    fn resolve_split_host_page(&mut self, va_page: u64, remap_gen: u64) -> usize {
        let slot = ((va_page >> 12) as usize) & 63;
        let entry = self.split_pages[slot];
        if entry.0 == va_page && entry.1 == remap_gen {
            return entry.2;
        }
        let pa_page = self.page_cache.translate_page(self.mm, va_page, remap_gen);
        if pa_page == crate::memory::PTE_UNMAPPED {
            return 0;
        }
        let host_page =
            self.page_cache
                .backing_page_ptr(self.backing_host, self.mm, pa_page, remap_gen);
        if host_page != 0 {
            self.split_pages[slot] = (va_page, remap_gen, host_page);
        }
        host_page
    }

    /// AVX2 implementation of [`Self::copy_words_from_backing_ptr`] for
    /// `dst.len() >= 16` words on little-endian x86-64 using unaligned 256-bit
    /// vector loads/stores (64 B/iter 2x unrolled, never creating `&[i32]`
    /// aliasing guest RAM).
    ///
    /// # Safety
    /// CPU must support AVX2, `ptr_addr` must be 4-byte aligned, and
    /// `[ptr_addr, ptr_addr + dst.len() * 4)` must lie inside a live
    /// contiguous slice of the linear DRAM backing view.
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_ptr_alignment)]
    unsafe fn copy_words_from_backing_ptr_avx2(ptr_addr: usize, dst: &mut [i32]) {
        use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256};

        let len = dst.len();
        let mut idx = 0usize;
        let src_base = ptr_addr as *const i32;
        let dst_base = dst.as_mut_ptr();
        while idx + 16 <= len {
            // SAFETY: `idx + 16 <= len` keeps both 32-byte unaligned loads and
            // stores strictly within the caller-validated backing slice and `dst`.
            unsafe {
                let v0 = _mm256_loadu_si256(src_base.add(idx).cast::<__m256i>());
                let v1 = _mm256_loadu_si256(src_base.add(idx + 8).cast::<__m256i>());
                _mm256_storeu_si256(dst_base.add(idx).cast::<__m256i>(), v0);
                _mm256_storeu_si256(dst_base.add(idx + 8).cast::<__m256i>(), v1);
            }
            idx += 16;
        }
        if idx + 8 <= len {
            // SAFETY: `idx + 8 <= len` keeps the 32-byte unaligned load/store in bounds.
            unsafe {
                let v0 = _mm256_loadu_si256(src_base.add(idx).cast::<__m256i>());
                _mm256_storeu_si256(dst_base.add(idx).cast::<__m256i>(), v0);
            }
            idx += 8;
        }
        if idx < len {
            // SAFETY: `ptr_addr + idx * 4` is 4-byte aligned and in bounds.
            let src_rem = unsafe {
                std::slice::from_raw_parts((ptr_addr + idx * 4) as *const AtomicU32, len - idx)
            };
            for (out, atom) in dst[idx..].iter_mut().zip(src_rem) {
                *out = atom.load(Ordering::Relaxed) as i32;
            }
        }
    }

    /// Copies `dst.len()` 32-bit little-endian pushbuffer words from a
    /// validated 4-byte-aligned linear DRAM backing address `ptr_addr` using
    /// AVX2 `_mm256_loadu_si256`/`_mm256_storeu_si256` for `>= 16` words on
    /// x86-64 or relaxed atomics (4x-unrolled 64-bit aligned loads at 32 B/iter
    /// on little-endian for `>= 4` words, with exact pair and single-word
    /// tails), never creating `&[i32]` aliasing guest RAM.
    ///
    /// # Safety
    /// Caller must ensure `ptr_addr` is 4-byte aligned and
    /// `[ptr_addr, ptr_addr + dst.len() * 4)` lies inside a live contiguous
    /// slice of the linear DRAM backing view.
    #[inline]
    unsafe fn copy_words_from_backing_ptr(ptr_addr: usize, dst: &mut [i32], avx2: bool) {
        let len = dst.len();
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        if len >= 16 && avx2 {
            // SAFETY: `avx2` was verified via `is_x86_feature_detected!("avx2")`
            // and caller validated `ptr_addr` alignment and bounds.
            unsafe {
                Self::copy_words_from_backing_ptr_avx2(ptr_addr, dst);
            }
            return;
        }
        #[cfg(not(all(target_arch = "x86_64", target_endian = "little")))]
        let _ = avx2;
        #[cfg(target_endian = "little")]
        if len >= 4 {
            let mut cur_ptr = ptr_addr;
            let rest = if cur_ptr.trailing_zeros() >= 3 {
                dst
            } else {
                // SAFETY: `cur_ptr` is 4-byte aligned and `len >= 4` so `dst[0]` is in-bounds.
                let atom = unsafe { &*(cur_ptr as *const AtomicU32) };
                let (first, tail) = dst.split_at_mut(1);
                first[0] = atom.load(Ordering::Relaxed) as i32;
                cur_ptr += 4;
                tail
            };
            let pairs = rest.len() / 2;
            let (pair_dst, tail_dst) = rest.split_at_mut(pairs * 2);
            // SAFETY: `cur_ptr` is 8-byte aligned and `pairs * 8` bytes fit
            // inside the caller-validated backing slice.
            let src64 = unsafe {
                std::slice::from_raw_parts(cur_ptr as *const std::sync::atomic::AtomicU64, pairs)
            };
            let quads = pairs / 4;
            let (quad_dst, rem_pair_dst) = pair_dst.split_at_mut(quads * 8);
            let (quad_src, rem_pair_src) = src64.split_at(quads * 4);
            for (out, atoms) in quad_dst.chunks_exact_mut(8).zip(quad_src.chunks_exact(4)) {
                let p0 = atoms[0].load(Ordering::Relaxed);
                let p1 = atoms[1].load(Ordering::Relaxed);
                let p2 = atoms[2].load(Ordering::Relaxed);
                let p3 = atoms[3].load(Ordering::Relaxed);
                out[0] = p0 as i32;
                out[1] = (p0 >> 32) as i32;
                out[2] = p1 as i32;
                out[3] = (p1 >> 32) as i32;
                out[4] = p2 as i32;
                out[5] = (p2 >> 32) as i32;
                out[6] = p3 as i32;
                out[7] = (p3 >> 32) as i32;
            }
            for (out, atom) in rem_pair_dst.chunks_exact_mut(2).zip(rem_pair_src) {
                let packed = atom.load(Ordering::Relaxed);
                out[0] = packed as i32;
                out[1] = (packed >> 32) as i32;
            }
            if let Some(last) = tail_dst.first_mut() {
                let tail_ptr = cur_ptr + pairs * 8;
                // SAFETY: `tail_ptr` is 4-byte aligned and within bounds.
                let atom = unsafe { &*(tail_ptr as *const AtomicU32) };
                *last = atom.load(Ordering::Relaxed) as i32;
            }
            return;
        }
        // SAFETY: Caller verified `ptr_addr` is 4-byte aligned and in-bounds.
        let src = unsafe { std::slice::from_raw_parts(ptr_addr as *const AtomicU32, len) };
        for (out, atom) in dst.iter_mut().zip(src) {
            *out = u32::from_le(atom.load(Ordering::Relaxed)) as i32;
        }
    }

    #[inline]
    fn read_lazy_untracked(&mut self, address: u64, count: u32) {
        self.read_lazy_untracked_with_pages(
            address,
            count,
            crate::memory::PTE_UNMAPPED,
            0,
            crate::memory::PTE_UNMAPPED,
            0,
        );
    }

    #[inline]
    fn read_lazy_untracked_with_pages(
        &mut self,
        address: u64,
        count: u32,
        known_pa0: u64,
        known_host0: usize,
        known_pa1: u64,
        known_host1: usize,
    ) {
        let word_count = count as usize;
        if self.scratch_words.len() < word_count {
            self.scratch_words.resize(word_count, 0);
        }
        let byte_len = word_count * 4;
        if byte_len != 0 {
            let page = address & !0xFFF;
            let off = address & 0xFFF;
            let end_in_page = off + (byte_len as u64);
            if end_in_page <= 0x1000 {
                if known_host0 != 0 && off.trailing_zeros() >= 2 {
                    let words = &mut self.scratch_words[..word_count];
                    // SAFETY: `known_host0` was validated as a 4-byte-aligned
                    // 4 KiB linear-DRAM backing page, `off` is 4-byte aligned, and
                    // `off + word_count * 4 <= 0x1000`.
                    unsafe {
                        Self::copy_words_from_backing_ptr(
                            known_host0 + (off as usize),
                            words,
                            self.avx2,
                        );
                    }
                    self.current_lazy_len = word_count;
                    return;
                }
                let remap_gen = self.mm.remap_generation();
                let pa_page = if known_pa0 == crate::memory::PTE_UNMAPPED {
                    self.page_cache.translate_page(self.mm, page, remap_gen)
                } else {
                    known_pa0
                };
                if pa_page != crate::memory::PTE_UNMAPPED {
                    let words = &mut self.scratch_words[..word_count];
                    if (off & 3) == 0 {
                        let host_page = self.page_cache.backing_page_ptr(
                            self.backing_host,
                            self.mm,
                            pa_page,
                            remap_gen,
                        );
                        if host_page != 0 {
                            // SAFETY: `host_page` is a validated 4 KiB page inside
                            // linear DRAM backing, `off` is 4-byte aligned, and
                            // `off + word_count * 4 <= 0x1000`.
                            unsafe {
                                Self::copy_words_from_backing_ptr(
                                    host_page + (off as usize),
                                    words,
                                    self.avx2,
                                );
                            }
                            self.current_lazy_len = word_count;
                            return;
                        }
                    }
                    let pa = pa_page | off;
                    // SAFETY: `words` are initialized `i32`s, valid for any byte pattern.
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), byte_len)
                    };
                    self.mm.physical().read(pa, bytes);
                    #[cfg(target_endian = "big")]
                    for w in words.iter_mut() {
                        *w = i32::from_le(*w);
                    }
                    self.current_lazy_len = word_count;
                    return;
                }
            } else if end_in_page <= 0x2000 {
                let first_len = (0x1000 - off) as usize;
                if known_host0 != 0 && known_host1 != 0 && first_len.trailing_zeros() >= 2 {
                    let words = &mut self.scratch_words[..word_count];
                    if known_host0.checked_add(0x1000) == Some(known_host1) {
                        // SAFETY: `known_host0` and `known_host1` are contiguous
                        // validated 4 KiB linear-DRAM backing pages, `(off & 3) == 0`,
                        // and `end_in_page <= 0x2000`.
                        unsafe {
                            Self::copy_words_from_backing_ptr(
                                known_host0 + (off as usize),
                                words,
                                self.avx2,
                            );
                        }
                    } else {
                        let first_words = first_len / 4;
                        let (w0, w1) = words.split_at_mut(first_words);
                        // SAFETY: `known_host0` and `known_host1` are validated 4 KiB
                        // linear-DRAM backing pages, `(off & 3) == 0` since `first_len`
                        // is a multiple of 4, and `end_in_page <= 0x2000`.
                        unsafe {
                            Self::copy_words_from_backing_ptr(
                                known_host0 + (off as usize),
                                w0,
                                self.avx2,
                            );
                            Self::copy_words_from_backing_ptr(known_host1, w1, self.avx2);
                        }
                    }
                    self.current_lazy_len = word_count;
                    return;
                }
                let remap_gen = self.mm.remap_generation();
                let pa0 = if known_pa0 == crate::memory::PTE_UNMAPPED {
                    self.page_cache.translate_page(self.mm, page, remap_gen)
                } else {
                    known_pa0
                };
                let pa1 = if pa0 == crate::memory::PTE_UNMAPPED {
                    crate::memory::PTE_UNMAPPED
                } else if known_pa1 == crate::memory::PTE_UNMAPPED {
                    self.page_cache
                        .translate_page(self.mm, page.wrapping_add(0x1000), remap_gen)
                } else {
                    known_pa1
                };
                if pa0 != crate::memory::PTE_UNMAPPED && pa1 != crate::memory::PTE_UNMAPPED {
                    let words = &mut self.scratch_words[..word_count];
                    if (first_len & 3) == 0 {
                        let host0 = if known_host0 == 0 {
                            self.page_cache.backing_page_ptr(
                                self.backing_host,
                                self.mm,
                                pa0,
                                remap_gen,
                            )
                        } else {
                            known_host0
                        };
                        let host1 = if host0 == 0 {
                            0
                        } else if known_host1 == 0 {
                            self.page_cache.backing_page_ptr(
                                self.backing_host,
                                self.mm,
                                pa1,
                                remap_gen,
                            )
                        } else {
                            known_host1
                        };
                        if host0 != 0 && host1 != 0 {
                            if host0.checked_add(0x1000) == Some(host1) {
                                // SAFETY: `host0` and `host1` are contiguous validated
                                // 4 KiB backing pages and `(off & 3) == 0`.
                                unsafe {
                                    Self::copy_words_from_backing_ptr(
                                        host0 + (off as usize),
                                        words,
                                        self.avx2,
                                    );
                                }
                            } else {
                                let first_words = first_len / 4;
                                let (w0, w1) = words.split_at_mut(first_words);
                                // SAFETY: `host0` and `host1` are validated 4 KiB
                                // backing pages and `(off & 3) == 0` since `first_len`
                                // is a multiple of 4.
                                unsafe {
                                    Self::copy_words_from_backing_ptr(
                                        host0 + (off as usize),
                                        w0,
                                        self.avx2,
                                    );
                                    Self::copy_words_from_backing_ptr(host1, w1, self.avx2);
                                }
                            }
                            self.current_lazy_len = word_count;
                            return;
                        }
                    }
                    // SAFETY: `words` are initialized `i32`s, valid for any byte pattern.
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), byte_len)
                    };
                    let phys = self.mm.physical();
                    phys.read(pa0 | off, &mut bytes[..first_len]);
                    phys.read(pa1, &mut bytes[first_len..]);
                    #[cfg(target_endian = "big")]
                    for w in words.iter_mut() {
                        *w = i32::from_le(*w);
                    }
                    self.current_lazy_len = word_count;
                    return;
                }
            }
            let words = &mut self.scratch_words[..word_count];
            CommandBuffer::read_words(self.mm, address, false, words);
        }
        self.current_lazy_len = word_count;
    }

    #[inline]
    fn read_lazy_untracked_with_host_pages(
        &mut self,
        address: u64,
        count: u32,
        host_pages: &[usize],
        contiguous: bool,
    ) {
        let word_count = count as usize;
        if self.scratch_words.len() < word_count {
            self.scratch_words.resize(word_count, 0);
        }
        let byte_len = word_count * 4;
        if byte_len != 0 {
            let off = address & 0xFFF;
            let end_in_span = off + (byte_len as u64);
            let expected_pages = ((end_in_span - 1) >> 12) as usize + 1;
            let words = &mut self.scratch_words[..word_count];
            if host_pages.len() == expected_pages && off.trailing_zeros() >= 2 {
                if contiguous && host_pages[0] != 0 {
                    debug_assert!(
                        host_pages
                            .iter()
                            .enumerate()
                            .all(|(i, &h)| host_pages[0].checked_add(i * 0x1000) == Some(h))
                    );
                    // SAFETY: Caller verified all `expected_pages` linear-DRAM
                    // backing pages are contiguous starting at `host_pages[0]`,
                    // `(off & 3) == 0`, and `off + byte_len <= expected_pages * 0x1000`.
                    unsafe {
                        Self::copy_words_from_backing_ptr(
                            host_pages[0] + (off as usize),
                            words,
                            self.avx2,
                        );
                    }
                    self.current_lazy_len = word_count;
                    return;
                }
                if !contiguous && host_pages.iter().all(|&h| h != 0) {
                    let first_words = (((0x1000 - off) as usize) / 4).min(word_count);
                    // SAFETY: Each `host_pages[i]` is a validated 4 KiB
                    // linear-DRAM backing page, `(off & 3) == 0`, and each
                    // slice fits inside its 4 KiB page.
                    unsafe {
                        Self::copy_words_from_backing_ptr(
                            host_pages[0] + (off as usize),
                            &mut words[..first_words],
                            self.avx2,
                        );
                        let mut cursor = first_words;
                        for &host_page in &host_pages[1..] {
                            let chunk = (word_count - cursor).min(0x1000 / 4);
                            Self::copy_words_from_backing_ptr(
                                host_page,
                                &mut words[cursor..cursor + chunk],
                                self.avx2,
                            );
                            cursor += chunk;
                        }
                    }
                    self.current_lazy_len = word_count;
                    return;
                }
            }
            CommandBuffer::read_words(self.mm, address, false, words);
        }
        self.current_lazy_len = word_count;
    }

    fn into_outcome(mut self) -> RunCbOutcome {
        if let Some(cur) = self.current.take() {
            if let Some(words) = cur.words {
                words.recycle(&self.device.prefetch_pool);
            }
        }
        self.outcome
    }
}

impl FifoEntryFeed for BatchEntryFeed<'_> {
    #[inline]
    fn current_words(&self) -> (u64, &[i32]) {
        let cb = self.current.as_ref().expect("active batch entry");
        let slice = match cb.words.as_ref() {
            Some(prefetched) => prefetched.as_slice(),
            None => &self.scratch_words[..self.current_lazy_len],
        };
        (cb.entry_address, slice)
    }

    #[inline]
    fn try_advance_sub0(
        &mut self,
        skip_flush: bool,
        min_words: usize,
        is_clean: &mut dyn FnMut(u64, usize) -> bool,
    ) -> bool {
        let mut check_clean = |va: u64, byte_len: usize| {
            is_clean(va, byte_len).then_some(crate::memory::PTE_UNMAPPED)
        };
        self.try_advance_sub0_with_pa(skip_flush, min_words, &mut check_clean)
    }

    #[inline]
    fn try_advance_sub0_with_pa(
        &mut self,
        skip_flush: bool,
        min_words: usize,
        check_clean: &mut dyn FnMut(u64, usize) -> Option<u64>,
    ) -> bool {
        match self.try_advance_sub0_step(skip_flush, min_words) {
            Sub0AdvanceStep::Stop => false,
            Sub0AdvanceStep::Advanced | Sub0AdvanceStep::AdvancedSamePage(_) => true,
            Sub0AdvanceStep::NeedsCleanCheck {
                entry_address,
                entry_count,
            } => {
                if let Some(pa_page) = check_clean(entry_address, (entry_count as usize) * 4) {
                    self.commit_advance_sub0_lazy(pa_page, 0, false);
                    true
                } else {
                    false
                }
            }
        }
    }

    #[inline]
    fn try_advance_sub0_step(&mut self, skip_flush: bool, min_words: usize) -> Sub0AdvanceStep {
        const EMPTY: [(u64, usize); BURST_PB_CLEAN_PAGES] = [(u64::MAX, 0); BURST_PB_CLEAN_PAGES];
        self.try_advance_sub0_step_same_page(skip_flush, min_words, &EMPTY)
    }

    #[inline]
    fn try_advance_sub0_step_same_page(
        &mut self,
        skip_flush: bool,
        min_words: usize,
        cached_pages: &[(u64, usize); BURST_PB_CLEAN_PAGES],
    ) -> Sub0AdvanceStep {
        const MAX_COALESCE_WORDS: usize = 1024;

        #[inline]
        fn find_cached_page(
            cached_pages: &[(u64, usize); BURST_PB_CLEAN_PAGES],
            target_page: u64,
        ) -> Option<(u8, usize)> {
            const { assert!(BURST_PB_CLEAN_PAGES == 16) };
            let base = (((target_page >> 12) as usize) & 7) << 1;
            let (va0, host0) = cached_pages[base];
            if host0 != 0 && va0 == target_page {
                return Some((base as u8, host0));
            }
            let (va1, host1) = cached_pages[base + 1];
            if host1 != 0 && va1 == target_page {
                return Some(((base + 1) as u8, host1));
            }
            None
        }

        if self.pb_trace || self.vdec_trace {
            return Sub0AdvanceStep::Stop;
        }
        if !self.device.ib_enable
            || (self.device.interrupt.load(Ordering::Relaxed)
                && self.device.interrupt.load(Ordering::Acquire))
        {
            return Sub0AdvanceStep::Stop;
        }
        let skips = if skip_flush {
            0
        } else {
            let s = {
                let r = self.device.flush_skips.load(Ordering::Relaxed);
                if r == 0 {
                    0
                } else {
                    self.device.flush_skips.load(Ordering::Acquire)
                }
            };
            if self.has_urgent_blocked_now() && s == 0 {
                return Sub0AdvanceStep::Stop;
            }
            if self.entries_in_window >= MAX_BATCH_ENTRIES
                || self.words_in_window >= MAX_BATCH_WORDS
            {
                return Sub0AdvanceStep::Stop;
            }
            s
        };
        let Some(front) = self.queue.front() else {
            return Sub0AdvanceStep::Stop;
        };
        if front.processor_id != self.processor_id
            || front.starts_submission.is_some()
            || (front.entry_count as usize) < min_words
        {
            return Sub0AdvanceStep::Stop;
        }
        let is_lazy = front.words.is_none();
        let entry_address = front.entry_address;
        let entry_count = front.entry_count;
        let off = entry_address & 0xFFF;
        let entry_page = entry_address & !0xFFF;
        let end_in_page = off + u64::from(entry_count) * 4;
        let aligned = is_lazy && off.trailing_zeros() >= 2;
        let aligned_single_page = aligned && end_in_page <= 0x1000;
        let aligned_two_page = aligned && end_in_page > 0x1000 && end_in_page <= 0x2000;
        let matched_page = if aligned_single_page {
            find_cached_page(cached_pages, entry_page)
        } else {
            None
        };
        let matched_two_page = if aligned_two_page {
            match (
                find_cached_page(cached_pages, entry_page),
                find_cached_page(cached_pages, entry_page.wrapping_add(0x1000)),
            ) {
                (Some((_, host0)), Some((idx1, host1))) => Some((idx1, host0, host1)),
                _ => None,
            }
        } else {
            None
        };
        let mut hit_same_page: Option<u8> = None;
        if is_lazy && !skip_flush {
            if skips == 0 {
                if let Some((page_idx, _)) = matched_page {
                    hit_same_page = Some(page_idx);
                } else if let Some((page1_idx, _, _)) = matched_two_page {
                    hit_same_page = Some(page1_idx);
                } else {
                    return Sub0AdvanceStep::NeedsCleanCheck {
                        entry_address,
                        entry_count,
                    };
                }
            } else {
                self.device.flush_skips.fetch_sub(1, Ordering::AcqRel);
            }
        }
        if let Some(old) = self.current.take() {
            if let Some(words) = old.words {
                words.recycle(&self.device.prefetch_pool);
            }
            self.any_completed = true;
        }
        self.coalesced_tails.clear();
        let mut next = self.queue.pop_front().expect("checked front");
        let mut word_count = entry_count as usize;
        self.entries_in_window += 1;
        self.words_in_window += word_count;
        if is_lazy {
            if let Some((_, cached_host_page_ptr)) = matched_page {
                // Coalesce consecutive contiguous same-page `Prefetch` lazy
                // micro-entries (up to 1024 words / page end, respecting batch
                // window limits) into a single `scratch_words` fill. Never
                // coalesce across `CommandBufferType::NoPrefetch` (`Entry1Sync::Wait`)
                // boundaries, and record each merged follow-up entry so a
                // mid-entry semaphore yield restores unstarted entries lazily.
                if !skip_flush
                    && skips == 0
                    && hit_same_page.is_some()
                    && next.cb_type == CommandBufferType::Prefetch
                {
                    let page_end = entry_page + 0x1000;
                    let mut cur_end = entry_address + (word_count as u64) * 4;
                    while word_count < MAX_COALESCE_WORDS
                        && cur_end < page_end
                        && self.entries_in_window < MAX_BATCH_ENTRIES
                        && self.words_in_window < MAX_BATCH_WORDS
                    {
                        let Some(peek) = self.queue.front() else {
                            break;
                        };
                        let peek_words = peek.entry_count as usize;
                        let peek_bytes = u64::from(peek.entry_count) * 4;
                        if peek.entry_address != cur_end
                            || peek.processor_id != self.processor_id
                            || peek.cb_type != CommandBufferType::Prefetch
                            || peek.starts_submission.is_some()
                            || peek.words.is_some()
                            || cur_end.saturating_add(peek_bytes) > page_end
                            || word_count + peek_words > MAX_COALESCE_WORDS
                            || self.words_in_window + peek_words > MAX_BATCH_WORDS
                        {
                            break;
                        }
                        let popped = self.queue.pop_front().expect("checked front");
                        self.coalesced_tails.push((
                            word_count,
                            popped.entry_address,
                            popped.entry_count,
                        ));
                        word_count += peek_words;
                        cur_end += peek_bytes;
                        self.entries_in_window += 1;
                        self.words_in_window += peek_words;
                    }
                    next.entry_count = word_count as u32;
                }
                if self.scratch_words.len() < word_count {
                    self.scratch_words.resize(word_count, 0);
                }
                if word_count != 0 {
                    let words = &mut self.scratch_words[..word_count];
                    // SAFETY: Caller verified `cached_host_page_ptr` is a live
                    // 4-byte-aligned 4 KiB linear-DRAM backing page for
                    // `entry_page`, `(off & 3) == 0`, and
                    // `off + word_count * 4 <= 0x1000`.
                    unsafe {
                        Self::copy_words_from_backing_ptr(
                            cached_host_page_ptr + (off as usize),
                            words,
                            self.avx2,
                        );
                    }
                }
                self.current_lazy_len = word_count;
            } else if let Some((_, host0, host1)) = matched_two_page {
                if self.scratch_words.len() < word_count {
                    self.scratch_words.resize(word_count, 0);
                }
                if word_count != 0 {
                    let words = &mut self.scratch_words[..word_count];
                    if host0.checked_add(0x1000) == Some(host1) {
                        // SAFETY: Caller verified `host0` and `host1` are contiguous
                        // live 4-byte-aligned 4 KiB linear-DRAM backing pages,
                        // `(off & 3) == 0`, and `off + word_count * 4 <= 0x2000`.
                        unsafe {
                            Self::copy_words_from_backing_ptr(
                                host0 + (off as usize),
                                words,
                                self.avx2,
                            );
                        }
                    } else {
                        let first_words = ((0x1000 - off) as usize) / 4;
                        let (w0, w1) = words.split_at_mut(first_words);
                        // SAFETY: Caller verified `host0` and `host1` are live
                        // 4-byte-aligned 4 KiB linear-DRAM backing pages, `(off & 3) == 0`,
                        // `off + first_words * 4 == 0x1000`, and `w1.len() * 4 <= 0x1000`.
                        unsafe {
                            Self::copy_words_from_backing_ptr(
                                host0 + (off as usize),
                                w0,
                                self.avx2,
                            );
                            Self::copy_words_from_backing_ptr(host1, w1, self.avx2);
                        }
                    }
                }
                self.current_lazy_len = word_count;
            } else if skip_flush && (aligned_single_page || aligned_two_page) {
                let remap_gen = self.mm.remap_generation();
                if aligned_single_page {
                    let host0 = self.resolve_split_host_page(entry_page, remap_gen);
                    if host0 != 0 {
                        if self.scratch_words.len() < word_count {
                            self.scratch_words.resize(word_count, 0);
                        }
                        if word_count != 0 {
                            let words = &mut self.scratch_words[..word_count];
                            // SAFETY: `host0` is a validated 4-byte-aligned 4 KiB
                            // linear-DRAM backing page, `(off & 3) == 0`, and
                            // `off + word_count * 4 <= 0x1000`.
                            unsafe {
                                Self::copy_words_from_backing_ptr(
                                    host0 + (off as usize),
                                    words,
                                    self.avx2,
                                );
                            }
                        }
                        self.current_lazy_len = word_count;
                    } else {
                        self.read_lazy_untracked(entry_address, entry_count);
                    }
                } else {
                    let host0 = self.resolve_split_host_page(entry_page, remap_gen);
                    let host1 = if host0 != 0 {
                        self.resolve_split_host_page(entry_page.wrapping_add(0x1000), remap_gen)
                    } else {
                        0
                    };
                    if host0 != 0 && host1 != 0 {
                        if self.scratch_words.len() < word_count {
                            self.scratch_words.resize(word_count, 0);
                        }
                        if word_count != 0 {
                            let words = &mut self.scratch_words[..word_count];
                            if host0.checked_add(0x1000) == Some(host1) {
                                // SAFETY: `host0` and `host1` are contiguous validated
                                // 4 KiB backing pages, `(off & 3) == 0`, and
                                // `off + word_count * 4 <= 0x2000`.
                                unsafe {
                                    Self::copy_words_from_backing_ptr(
                                        host0 + (off as usize),
                                        words,
                                        self.avx2,
                                    );
                                }
                            } else {
                                let first_words = ((0x1000 - off) as usize) / 4;
                                let (w0, w1) = words.split_at_mut(first_words);
                                // SAFETY: `host0` and `host1` are validated 4 KiB
                                // backing pages, `(off & 3) == 0`, `off + first_words * 4 == 0x1000`,
                                // and `w1.len() * 4 <= 0x1000`.
                                unsafe {
                                    Self::copy_words_from_backing_ptr(
                                        host0 + (off as usize),
                                        w0,
                                        self.avx2,
                                    );
                                    Self::copy_words_from_backing_ptr(host1, w1, self.avx2);
                                }
                            }
                        }
                        self.current_lazy_len = word_count;
                    } else {
                        self.read_lazy_untracked(entry_address, entry_count);
                    }
                }
            } else {
                self.read_lazy_untracked(entry_address, entry_count);
            }
        }
        self.current = Some(next);
        hit_same_page.map_or(Sub0AdvanceStep::Advanced, Sub0AdvanceStep::AdvancedSamePage)
    }

    #[inline]
    fn peek_and_pop_split_words_small(
        &mut self,
        exact_count: usize,
        out: &mut [i32; 5],
    ) -> Option<u64> {
        if exact_count == 0 || exact_count > 5 || self.pb_trace || self.vdec_trace {
            return None;
        }
        if !self.device.ib_enable
            || (self.device.interrupt.load(Ordering::Relaxed)
                && self.device.interrupt.load(Ordering::Acquire))
        {
            return None;
        }
        let front = self.queue.front()?;
        // Never stitch across processor or submission boundaries, and require
        // an exact word-count match (`CommandBufferType::NoPrefetch` is safe
        // because Entry N finished, staged UBOs were flushed, and we never
        // coalesce past Entry N+1).
        if front.processor_id != self.processor_id
            || front.starts_submission.is_some()
            || front.entry_count as usize != exact_count
        {
            return None;
        }
        if let Some(old) = self.current.take() {
            if let Some(words) = old.words {
                words.recycle(&self.device.prefetch_pool);
            }
            self.any_completed = true;
        }
        self.coalesced_tails.clear();
        let next = self.queue.pop_front().expect("checked front");
        let entry_address = next.entry_address;
        self.entries_in_window += 1;
        self.words_in_window += exact_count;
        let dst = &mut out[..exact_count];
        if let Some(prefetched) = next.words {
            let slice = prefetched.as_slice();
            debug_assert_eq!(slice.len(), exact_count);
            dst.copy_from_slice(&slice[..exact_count]);
            prefetched.recycle(&self.device.prefetch_pool);
        } else {
            let off = entry_address & 0xFFF;
            let entry_page = entry_address & !0xFFF;
            let end_in_page = off + (exact_count as u64) * 4;
            if off.trailing_zeros() >= 2 && end_in_page <= 0x1000 {
                let remap_gen = self.mm.remap_generation();
                let host0 = self.resolve_split_host_page(entry_page, remap_gen);
                if host0 != 0 {
                    // SAFETY: `host0` is a validated 4-byte-aligned 4 KiB
                    // linear-DRAM backing page, `(off & 3) == 0`, and
                    // `off + exact_count * 4 <= 0x1000`.
                    unsafe {
                        Self::copy_words_from_backing_ptr(host0 + (off as usize), dst, self.avx2);
                    }
                } else {
                    CommandBuffer::read_words(self.mm, entry_address, false, dst);
                }
            } else if off.trailing_zeros() >= 2 && end_in_page <= 0x2000 {
                let remap_gen = self.mm.remap_generation();
                let host0 = self.resolve_split_host_page(entry_page, remap_gen);
                let host1 = if host0 != 0 {
                    self.resolve_split_host_page(entry_page.wrapping_add(0x1000), remap_gen)
                } else {
                    0
                };
                if host0 != 0 && host1 != 0 {
                    if host0.checked_add(0x1000) == Some(host1) {
                        // SAFETY: `host0` and `host1` are contiguous validated
                        // 4 KiB backing pages, `(off & 3) == 0`, and
                        // `off + exact_count * 4 <= 0x2000`.
                        unsafe {
                            Self::copy_words_from_backing_ptr(
                                host0 + (off as usize),
                                dst,
                                self.avx2,
                            );
                        }
                    } else {
                        let first_words = ((0x1000 - off) as usize) / 4;
                        let (w0, w1) = dst.split_at_mut(first_words);
                        // SAFETY: `host0` and `host1` are validated 4 KiB
                        // backing pages, `(off & 3) == 0`, and
                        // `off + first_words * 4 == 0x1000`.
                        unsafe {
                            Self::copy_words_from_backing_ptr(
                                host0 + (off as usize),
                                w0,
                                self.avx2,
                            );
                            Self::copy_words_from_backing_ptr(host1, w1, self.avx2);
                        }
                    }
                } else {
                    CommandBuffer::read_words(self.mm, entry_address, false, dst);
                }
            } else {
                CommandBuffer::read_words(self.mm, entry_address, false, dst);
            }
        }
        // Keep a valid zero-length active entry so `current_words()` remains safe
        // if a subsequent `AdvanceEnd` returns `Stop` and hands back to `GPFifoProcessor`.
        self.current_lazy_len = 0;
        self.current = Some(CommandBuffer {
            processor_id: self.processor_id,
            cb_type: next.cb_type,
            words: None,
            entry_address,
            entry_count: 0,
            starts_submission: None,
        });
        Some(entry_address)
    }

    #[inline]
    fn commit_advance_sub0_lazy(
        &mut self,
        known_pa_page: u64,
        known_host_page_ptr: usize,
        whole_page_clean: bool,
    ) {
        const MAX_COALESCE_WORDS: usize = 1024;
        if whole_page_clean && known_host_page_ptr != 0 {
            if let Some(old) = self.current.take() {
                if let Some(words) = old.words {
                    words.recycle(&self.device.prefetch_pool);
                }
                self.any_completed = true;
            }
            self.coalesced_tails.clear();
            let mut next = self.queue.pop_front().expect("checked front");
            let entry_address = next.entry_address;
            let mut word_count = next.entry_count as usize;
            self.entries_in_window += 1;
            self.words_in_window += word_count;
            let off = entry_address & 0xFFF;
            let entry_page = entry_address & !0xFFF;
            let end_in_page = off + (word_count as u64) * 4;
            if off.trailing_zeros() >= 2 && end_in_page <= 0x1000 {
                // Coalesce consecutive contiguous same-page `Prefetch` lazy
                // micro-entries on a verified whole-page-clean pushbuffer page,
                // recording each merged tail for semaphore-yield restoration.
                if next.cb_type == CommandBufferType::Prefetch {
                    let page_end = entry_page + 0x1000;
                    let mut cur_end = entry_address + (word_count as u64) * 4;
                    while word_count < MAX_COALESCE_WORDS
                        && cur_end < page_end
                        && self.entries_in_window < MAX_BATCH_ENTRIES
                        && self.words_in_window < MAX_BATCH_WORDS
                    {
                        let Some(peek) = self.queue.front() else {
                            break;
                        };
                        let peek_words = peek.entry_count as usize;
                        let peek_bytes = u64::from(peek.entry_count) * 4;
                        if peek.entry_address != cur_end
                            || peek.processor_id != self.processor_id
                            || peek.cb_type != CommandBufferType::Prefetch
                            || peek.starts_submission.is_some()
                            || peek.words.is_some()
                            || cur_end.saturating_add(peek_bytes) > page_end
                            || word_count + peek_words > MAX_COALESCE_WORDS
                            || self.words_in_window + peek_words > MAX_BATCH_WORDS
                        {
                            break;
                        }
                        let popped = self.queue.pop_front().expect("checked front");
                        self.coalesced_tails.push((
                            word_count,
                            popped.entry_address,
                            popped.entry_count,
                        ));
                        word_count += peek_words;
                        cur_end += peek_bytes;
                        self.entries_in_window += 1;
                        self.words_in_window += peek_words;
                    }
                    next.entry_count = word_count as u32;
                }
                if self.scratch_words.len() < word_count {
                    self.scratch_words.resize(word_count, 0);
                }
                if word_count != 0 {
                    let words = &mut self.scratch_words[..word_count];
                    // SAFETY: Caller verified `known_host_page_ptr` is a live
                    // 4-byte-aligned 4 KiB linear-DRAM backing page for
                    // `entry_page`, `(off & 3) == 0`, and
                    // `off + word_count * 4 <= 0x1000`.
                    unsafe {
                        Self::copy_words_from_backing_ptr(
                            known_host_page_ptr + (off as usize),
                            words,
                            self.avx2,
                        );
                    }
                }
                self.current_lazy_len = word_count;
                self.current = Some(next);
                return;
            }
            self.read_lazy_untracked_with_pages(
                entry_address,
                next.entry_count,
                known_pa_page,
                known_host_page_ptr,
                crate::memory::PTE_UNMAPPED,
                0,
            );
            self.current = Some(next);
            return;
        }
        self.commit_advance_sub0_lazy_two_page(
            known_pa_page,
            known_host_page_ptr,
            crate::memory::PTE_UNMAPPED,
            0,
        );
    }

    #[inline]
    fn commit_advance_sub0_lazy_two_page(
        &mut self,
        known_pa0: u64,
        known_host0: usize,
        known_pa1: u64,
        known_host1: usize,
    ) {
        if let Some(old) = self.current.take() {
            if let Some(words) = old.words {
                words.recycle(&self.device.prefetch_pool);
            }
            self.any_completed = true;
        }
        self.coalesced_tails.clear();
        let next = self.queue.pop_front().expect("checked front");
        let entry_address = next.entry_address;
        let entry_count = next.entry_count;
        self.entries_in_window += 1;
        self.words_in_window += entry_count as usize;
        self.read_lazy_untracked_with_pages(
            entry_address,
            entry_count,
            known_pa0,
            known_host0,
            known_pa1,
            known_host1,
        );
        self.current = Some(next);
    }

    #[inline]
    fn commit_advance_sub0_lazy_multi_page(&mut self, host_pages: &[usize], contiguous: bool) {
        if let Some(old) = self.current.take() {
            if let Some(words) = old.words {
                words.recycle(&self.device.prefetch_pool);
            }
            self.any_completed = true;
        }
        self.coalesced_tails.clear();
        let next = self.queue.pop_front().expect("checked front");
        let entry_address = next.entry_address;
        let entry_count = next.entry_count;
        self.entries_in_window += 1;
        self.words_in_window += entry_count as usize;
        self.read_lazy_untracked_with_host_pages(
            entry_address,
            entry_count,
            host_pages,
            contiguous,
        );
        self.current = Some(next);
    }

    #[inline]
    fn commit_advance_sub0_lazy_contiguous_span(&mut self, host_base: usize) {
        if let Some(old) = self.current.take() {
            if let Some(words) = old.words {
                words.recycle(&self.device.prefetch_pool);
            }
            self.any_completed = true;
        }
        self.coalesced_tails.clear();
        let next = self.queue.pop_front().expect("checked front");
        let entry_address = next.entry_address;
        let word_count = next.entry_count as usize;
        self.entries_in_window += 1;
        self.words_in_window += word_count;
        if self.scratch_words.len() < word_count {
            self.scratch_words.resize(word_count, 0);
        }
        if word_count != 0 {
            let words = &mut self.scratch_words[..word_count];
            if host_base != 0 && (host_base & 3) == 0 {
                // SAFETY: Caller verified `[host_base, host_base + word_count * 4)`
                // lies contiguously inside the live unprotected linear-DRAM
                // backing view and is 4-byte aligned.
                unsafe {
                    Self::copy_words_from_backing_ptr(host_base, words, self.avx2);
                }
            } else {
                CommandBuffer::read_words(self.mm, entry_address, false, words);
            }
        }
        self.current_lazy_len = word_count;
        self.current = Some(next);
    }

    fn finish_and_next(
        &mut self,
        yield_at: Option<usize>,
        on_submission: &mut dyn FnMut(SubmissionSerial),
        on_release_shared: &mut dyn FnMut(),
        try_clean_read: &mut dyn FnMut(u64, usize) -> bool,
    ) -> Option<(u64, bool)> {
        if let Some(cur) = self.current.take() {
            if self.pb_trace {
                eprintln!(
                    "[gpu-pb] done addr={:#x} yield={yield_at:?}",
                    cur.entry_address
                );
            }
            if let Some(resume_idx) = yield_at {
                let mut tail_end = self.current_lazy_len;
                let mut exact_lazy_tail: Option<(u64, u32)> = None;
                if cur.words.is_none() && !self.coalesced_tails.is_empty() {
                    let mut restored_entries = 0usize;
                    let mut restored_words = 0usize;
                    let mut first_tail_idx = self.coalesced_tails.len();
                    for (idx, &(word_off, addr, count)) in self.coalesced_tails.iter().enumerate() {
                        if word_off >= resume_idx {
                            first_tail_idx = idx;
                            tail_end = word_off;
                            if word_off == resume_idx {
                                exact_lazy_tail = Some((addr, count));
                            }
                            break;
                        }
                    }
                    let restore_start = if exact_lazy_tail.is_some() {
                        first_tail_idx + 1
                    } else {
                        first_tail_idx
                    };
                    for &(_, addr, count) in self.coalesced_tails[restore_start..].iter().rev() {
                        self.queue.push_front(CommandBuffer {
                            processor_id: cur.processor_id,
                            cb_type: CommandBufferType::Prefetch,
                            words: None,
                            entry_address: addr,
                            entry_count: count,
                            starts_submission: None,
                        });
                        restored_entries += 1;
                        restored_words += count as usize;
                    }
                    if let Some((_, count)) = exact_lazy_tail {
                        restored_entries += 1;
                        restored_words += count as usize;
                    }
                    self.entries_in_window =
                        self.entries_in_window.saturating_sub(restored_entries);
                    self.words_in_window = self.words_in_window.saturating_sub(restored_words);
                }
                self.coalesced_tails.clear();
                let tail = if let Some((entry_address, entry_count)) = exact_lazy_tail {
                    CommandBuffer {
                        processor_id: cur.processor_id,
                        cb_type: CommandBufferType::Prefetch,
                        words: None,
                        entry_address,
                        entry_count,
                        starts_submission: None,
                    }
                } else {
                    let remaining = match cur.words {
                        Some(words) => words.into_tail(resume_idx, &self.device.prefetch_pool),
                        None => PrefetchWords::copy_of(
                            &self.scratch_words[resume_idx..tail_end],
                            &self.device.prefetch_pool,
                        ),
                    };
                    let rem_count = remaining.as_slice().len() as u32;
                    CommandBuffer {
                        processor_id: cur.processor_id,
                        cb_type: CommandBufferType::Prefetch,
                        words: Some(remaining),
                        entry_address: cur.entry_address.wrapping_add((resume_idx as u64) * 4),
                        entry_count: rem_count,
                        starts_submission: None,
                    }
                };
                match YIELD_REASON.take() {
                    Some(YieldReason::Released) => {
                        self.queue.push_front(tail);
                        self.any_completed = true;
                        self.released_urgent = true;
                        if self.device.flush_skips.load(Ordering::Acquire) == 0 {
                            return None;
                        }
                    }
                    Some(YieldReason::Blocked(wait)) => {
                        self.outcome = RunCbOutcome::Yielded {
                            tail,
                            advanced: self.any_completed || resume_idx > 0,
                            semaphore: Some(wait),
                        };
                        return None;
                    }
                    None => {
                        self.outcome = RunCbOutcome::Yielded {
                            tail,
                            advanced: self.any_completed || resume_idx > 0,
                            semaphore: None,
                        };
                        return None;
                    }
                }
            } else {
                if let Some(words) = cur.words {
                    words.recycle(&self.device.prefetch_pool);
                }
                self.coalesced_tails.clear();
                self.any_completed = true;
            }
        }

        let (entry, force) = if let Some(first) = self.pending_first.take() {
            first
        } else {
            if !self.device.ib_enable
                || self.device.interrupt.load(Ordering::Acquire)
                || self
                    .queue
                    .front()
                    .is_none_or(|cb| cb.processor_id != self.processor_id)
            {
                return None;
            }
            if self.has_urgent_blocked_now() && self.device.flush_skips.load(Ordering::Acquire) == 0
            {
                return None;
            }
            if self.entries_in_window >= MAX_BATCH_ENTRIES
                || self.words_in_window >= MAX_BATCH_WORDS
            {
                on_release_shared();
                self.entries_in_window = 0;
                self.words_in_window = 0;
            }
            (self.queue.pop_front()?, false)
        };

        self.entries_in_window += 1;
        self.words_in_window += entry.entry_count as usize;
        if let Some(submission) = entry.starts_submission {
            on_submission(submission);
        }

        let entry_address = entry.entry_address;
        let entry_count = entry.entry_count;
        if let Some(prefetched) = entry.words.as_ref() {
            if self.pb_trace {
                let words = prefetched.as_slice();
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
        } else {
            let skips = self.device.flush_skips.load(Ordering::Acquire);
            let flush_command_buffer = if skips == 0 {
                true
            } else {
                self.device.flush_skips.fetch_sub(1, Ordering::AcqRel);
                false
            };
            if flush_command_buffer && !try_clean_read(entry_address, (entry_count as usize) * 4) {
                on_release_shared();
                let t0 = crate::engine::mme::macro_hle::flush_range_diag::enabled()
                    .then(std::time::Instant::now);
                let lazy_words = CommandBuffer::read_words_into(
                    self.mm,
                    entry_address,
                    entry_count,
                    true,
                    self.scratch_words,
                );
                if let Some(t0) = t0 {
                    crate::engine::mme::macro_hle::flush_range_diag::record(
                        crate::engine::mme::macro_hle::flush_range_diag::Site::PbTracked,
                        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    );
                }
                self.current_lazy_len = lazy_words.len();
            } else {
                self.read_lazy_untracked(entry_address, entry_count);
            }
            let lazy_words = &self.scratch_words[..self.current_lazy_len];
            if self.vdec_trace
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
                        self.mm.translate(entry_address),
                        lazy_words.len(),
                        ws.join(",")
                    );
                }
            }
            if self.pb_trace {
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
        }

        self.current = Some(entry);
        Some((entry_address, force))
    }
}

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
    /// Deduplicated table of active channel processors indexed by
    /// `CommandBuffer::processor_id` (eliminates per-entry `Arc` clone/drop RMWs).
    /// Slots of closed channels are empty until they are used again.
    processors: RwLock<Vec<Option<Arc<dyn FifoProcessor>>>>,
    /// Previous channel processor (for dirty-state detection on switch).
    prev_channel_processor: Mutex<Option<*const dyn FifoProcessor>>,
    /// Whether the IB (indirect buffer) engine is enabled.
    ib_enable: bool,
    /// Buffers of executed entries, for [`push_entries`](Self::push_entries) to
    /// prefetch new ones into.
    prefetch_pool: PrefetchPool,
    /// What the GPU thread sleeps on until there are new entries.
    signal: Arc<(Mutex<()>, Condvar)>,
    /// Whether [`signal_new_entries`](Self::signal_new_entries) was called since the
    /// GPU thread last waited. Kept for its next wait if it is busy, as there may
    /// not be any entries that would tell it otherwise.
    signaled: AtomicBool,
    /// Whether the GPU thread sleeps on `signal`, or is about to, so that it has to
    /// be notified.
    gpu_waiting: AtomicBool,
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
    /// Number of waits in a row that were only meant to look at the blocked
    /// channels again, see [`BLOCKED_BACKOFF`].
    blocked_polls: AtomicU32,
    /// Buffer for lazily read command words, kept for the next
    /// [`dispatch_calls`](Self::dispatch_calls).
    scratch_words: Mutex<Vec<i32>>,
    /// 64-slot 4 KiB VA->PA page translation cache reused across batches.
    lazy_page_cache: Mutex<Option<Box<LazyPageCache>>>,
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
            processors: RwLock::new(Vec::new()),
            prev_channel_processor: Mutex::new(None),
            ib_enable: true,
            prefetch_pool: ArrayQueue::new(PREFETCH_POOL_BUFFERS),
            signal: Arc::new((Mutex::new(()), Condvar::new())),
            signaled: AtomicBool::new(false),
            gpu_waiting: AtomicBool::new(false),
            interrupt: AtomicBool::new(false),
            flush_skips: AtomicI32::new(0),
            blocked_channels: Mutex::new(Vec::new()),
            has_blocked: AtomicBool::new(false),
            pending_ready: Mutex::new(VecDeque::new()),
            has_ready: AtomicBool::new(false),
            blocked_polls: AtomicU32::new(0),
            scratch_words: Mutex::new(Vec::new()),
            lazy_page_cache: Mutex::new(None),
        }
    }

    /// Signals that new command buffer entries are available.
    ///
    /// Wakes the GPU thread if it is blocked in [`wait_for_commands`](Self::wait_for_commands),
    /// and otherwise makes its next wait return early, without taking any lock.
    ///
    /// Also ends the submission that the calling thread was pushing.
    pub fn signal_new_entries(&self) {
        OPEN_SUBMISSION.set(None);
        self.signaled.store(true, Ordering::Release);
        // Pairs with the fence in `sleep_until_signaled`. Whichever of them comes
        // first, the other side sees what was stored ahead of it: either the GPU
        // thread finds the entries and the signal, or this finds it waiting.
        fence(Ordering::SeqCst);
        if !self.gpu_waiting.load(Ordering::Acquire) {
            return;
        }
        let (lock, cvar) = &*self.signal;
        // The GPU thread holds the lock from before it looks for entries until it
        // sleeps, so it cannot miss the notification in between.
        drop(lock.lock());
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
        self.blocked_polls.store(0, Ordering::Relaxed);
        *self.scratch_words.lock() = Vec::new();
        while self.prefetch_pool.pop().is_some() {}
        *self.prev_channel_processor.lock() = None;
        self.processors.write().clear();
    }

    /// Returns the deduplicated `u16` table index for `processor`, inserting it
    /// on first sight.
    ///
    /// Callers can pre-intern a channel's processor once at bind time and pass
    /// the returned id to [`Self::submit_gpfifo_batch_by_id`] to avoid per-call
    /// `processors.read()` scans and `Arc<dyn FifoProcessor>` refcount churn.
    ///
    /// The id is valid until [`Self::retire_processor`] is called with it.
    #[inline]
    pub fn intern_processor(&self, processor: &Arc<dyn FifoProcessor>) -> u16 {
        let find = |list: &[Option<Arc<dyn FifoProcessor>>]| {
            list.iter().position(|slot| {
                slot.as_ref()
                    .is_some_and(|existing| Arc::ptr_eq(existing, processor))
            })
        };
        if let Some(idx) = find(&self.processors.read()) {
            return idx as u16;
        }
        let mut list = self.processors.write();
        if let Some(idx) = find(&list) {
            return idx as u16;
        }
        let free = list.iter().position(Option::is_none);
        let idx = free.unwrap_or_else(|| {
            list.push(None);
            list.len() - 1
        });
        assert!(
            idx < usize::from(NO_PROCESSOR),
            "too many GPFIFO processors"
        );
        list[idx] = Some(Arc::clone(processor));
        idx as u16
    }

    /// Lets go of the processor that [`Self::intern_processor`] returned `processor_id`
    /// for, once everything that was pushed for it up to now is executed.
    ///
    /// Nothing may be pushed for it anymore, as the id may be given to another one then.
    pub fn retire_processor(&self, processor_id: u16) {
        // Not worth a signal, which would end the submission that this thread is in the
        // middle of. The GPU thread looks for entries often enough by itself.
        self.command_buffer_queue.push(CommandBuffer {
            processor_id: NO_PROCESSOR,
            cb_type: CommandBufferType::Retire(processor_id),
            words: None,
            entry_address: u64::MAX,
            entry_count: 0,
            starts_submission: None,
        });
    }

    /// Number of channel processors that are neither retired nor free to be dropped yet.
    #[must_use]
    pub fn processor_count(&self) -> usize {
        self.processors.read().iter().flatten().count()
    }

    /// Frees the slot of a retired processor that has no entries left.
    fn free_processor(&self, id: u16) {
        let slot = self
            .processors
            .write()
            .get_mut(usize::from(id))
            .and_then(Option::take);
        // Likely the last reference, and dropping a channel may take any kind of lock.
        if let Some(processor) = slot {
            self.forget_prev_processor(&processor);
        }
    }

    /// Has `processor` count as switched to the next time it runs. Also makes sure that
    /// another one that gets its address later does not pass for it.
    fn forget_prev_processor(&self, processor: &Arc<dyn FifoProcessor>) {
        let mut prev = self.prev_channel_processor.lock();
        if prev.is_some_and(|prev| std::ptr::addr_eq(prev, Arc::as_ptr(processor))) {
            *prev = None;
        }
    }

    /// Returns `None` if nothing should have been pushed for `id` anymore.
    #[inline]
    fn processor_by_id(&self, id: u16) -> Option<Arc<dyn FifoProcessor>> {
        self.processors
            .read()
            .get(usize::from(id))
            .and_then(Option::clone)
    }

    /// Pushes a host-originated command buffer (already in host memory).
    ///
    /// It belongs to the same submission as the entries that the calling thread pushed for
    /// `processor` right before, unless [`Self::signal_new_entries`] was called since, and
    /// otherwise to that of the entries to follow.
    pub fn push_host_command_buffer(
        &self,
        processor: Arc<dyn FifoProcessor>,
        command_buffer: Vec<i32>,
    ) {
        let count = command_buffer.len() as u32;
        let processor_id = self.intern_processor(&processor);
        let is_last = OpenSubmission::take(&processor).is_some_and(|open| open.has_entries);
        let starts_submission = (!is_last).then(|| {
            OpenSubmission::put(processor_id, &processor, false);
            SubmissionSerial::next()
        });
        let words = if command_buffer.len() <= INLINE_PREFETCH_WORDS {
            PrefetchWords::copy_of(&command_buffer, &self.prefetch_pool)
        } else {
            PrefetchWords::Heap(command_buffer)
        };
        self.command_buffer_queue.push(CommandBuffer {
            processor_id,
            cb_type: CommandBufferType::Prefetch,
            words: Some(words),
            entry_address: u64::MAX,
            entry_count: count,
            starts_submission,
        });
    }

    /// Pushes a host-originated `u32` command buffer slice directly into inline
    /// `PrefetchWords` storage (zero heap allocation for `<= 16` words).
    pub fn push_host_command_buffer_u32(&self, processor: Arc<dyn FifoProcessor>, words: &[u32]) {
        let count = words.len() as u32;
        let processor_id = self.intern_processor(&processor);
        let is_last = OpenSubmission::take(&processor).is_some_and(|open| open.has_entries);
        let starts_submission = (!is_last).then(|| {
            OpenSubmission::put(processor_id, &processor, false);
            SubmissionSerial::next()
        });
        self.command_buffer_queue.push(CommandBuffer {
            processor_id,
            cb_type: CommandBufferType::Prefetch,
            words: Some(PrefetchWords::copy_of_u32(words, &self.prefetch_pool)),
            entry_address: u64::MAX,
            entry_count: count,
            starts_submission,
        });
    }

    /// Atomically pushes one complete `SubmitGpfifo` submission using a
    /// pre-interned `processor_id` (from [`Self::intern_processor`]) and its
    /// GPU [`MemoryManager`], avoiding per-submission `Arc<dyn FifoProcessor>`
    /// refcount churn and `processors.read()` table lookup on hot `nvdrv` paths.
    pub fn submit_gpfifo_batch_by_id(
        &self,
        processor_id: u16,
        mm: &MemoryManager,
        wait_words: Option<&[u32]>,
        entries: &[u64],
        increment_words: Option<&[u32]>,
    ) {
        let is_started = OpenSubmission::take_by_id(processor_id).is_some();
        let mut starts_submission = (!is_started).then(SubmissionSerial::next);

        if let Some(words) = wait_words {
            self.command_buffer_queue.push(CommandBuffer {
                processor_id,
                cb_type: CommandBufferType::Prefetch,
                words: Some(PrefetchWords::copy_of_u32(words, &self.prefetch_pool)),
                entry_address: u64::MAX,
                entry_count: words.len() as u32,
                starts_submission: starts_submission.take(),
            });
        }

        if !entries.is_empty() {
            let mut before_barrier = true;
            for &raw_entry in entries {
                let entry = GpEntry {
                    entry0: raw_entry as u32,
                    entry1: (raw_entry >> 32) as u32,
                };
                let mut cb = Self::create_command_buffer(processor_id, entry);
                cb.starts_submission = starts_submission.take();

                if before_barrier && cb.cb_type == CommandBufferType::Prefetch {
                    cb.prefetch(mm, &self.prefetch_pool);
                }
                if cb.cb_type == CommandBufferType::NoPrefetch {
                    before_barrier = false;
                }

                self.command_buffer_queue.push(cb);
            }
        }

        if let Some(words) = increment_words {
            self.command_buffer_queue.push(CommandBuffer {
                processor_id,
                cb_type: CommandBufferType::Prefetch,
                words: Some(PrefetchWords::copy_of_u32(words, &self.prefetch_pool)),
                entry_address: u64::MAX,
                entry_count: words.len() as u32,
                starts_submission: starts_submission.take(),
            });
        }

        self.signal_new_entries();
    }

    /// Atomically pushes one complete `SubmitGpfifo` submission (optional wait
    /// buffer, raw GPFIFO entries, optional increment buffer) and wakes the GPU
    /// thread while interning `processor` only once and keeping small synthetic
    /// buffers inline with zero heap allocation.
    pub fn submit_gpfifo_batch(
        &self,
        processor: &Arc<dyn FifoProcessor>,
        wait_words: Option<&[u32]>,
        entries: &[u64],
        increment_words: Option<&[u32]>,
    ) {
        let processor_id = self.intern_processor(processor);
        self.submit_gpfifo_batch_by_id(
            processor_id,
            processor.memory_manager(),
            wait_words,
            entries,
            increment_words,
        );
    }

    /// Creates a [`CommandBuffer`] from a GPU FIFO entry.
    fn create_command_buffer(processor_id: u16, entry: GpEntry) -> CommandBuffer {
        let cb_type = if entry.entry1_sync() == Entry1Sync::Wait {
            CommandBufferType::NoPrefetch
        } else {
            CommandBufferType::Prefetch
        };

        let start_address =
            ((entry.entry0_get() as u64) << 2) | ((entry.entry1_get_hi() as u64) << 32);

        CommandBuffer {
            processor_id,
            cb_type,
            words: None,
            entry_address: start_address,
            entry_count: entry.entry1_length() as u32,
            starts_submission: None,
        }
    }

    /// Pushes GPU FIFO entries from a channel.
    ///
    /// Entries before the first barrier are eagerly prefetched into host memory. All of
    /// them are one submission, see [`Self::push_host_command_buffer`] for what else is.
    pub fn push_entries(&self, processor: Arc<dyn FifoProcessor>, entries: &[u64]) {
        let mm = processor.memory_manager();
        let mut before_barrier = true;
        let processor_id = self.intern_processor(&processor);
        let is_started = OpenSubmission::take(&processor).is_some_and(|open| !open.has_entries);
        // Without any entries, it is up to the host command buffer behind them to start it.
        if is_started || !entries.is_empty() {
            OpenSubmission::put(processor_id, &processor, true);
        }
        let mut starts_submission =
            (!is_started && !entries.is_empty()).then(SubmissionSerial::next);

        for &raw_entry in entries {
            // Reinterpret u64 as GpEntry (two u32 words, little-endian).
            let entry = GpEntry {
                entry0: raw_entry as u32,
                entry1: (raw_entry >> 32) as u32,
            };
            let mut cb = Self::create_command_buffer(processor_id, entry);
            cb.starts_submission = starts_submission.take();

            if before_barrier && cb.cb_type == CommandBufferType::Prefetch {
                cb.prefetch(mm, &self.prefetch_pool);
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
    /// Also returns `true` when it is time to look at blocked channels again,
    /// which is put off longer and longer while nothing happens.
    ///
    /// Only meant for the GPU thread, as a signal wakes no more than one.
    pub fn wait_for_commands_timeout(&self, timeout: Duration) -> bool {
        if self.has_commands() {
            self.blocked_polls.store(0, Ordering::Relaxed);
            return true;
        }

        let has_blocked = self.has_blocked.load(Ordering::Acquire);
        let polls = self.blocked_polls.load(Ordering::Relaxed);
        let effective_timeout = if has_blocked {
            timeout.min(blocked_backoff(polls))
        } else {
            timeout
        };
        if effective_timeout.is_zero() {
            if !self.signaled.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
        } else if cfg!(windows) && effective_timeout < Duration::from_millis(1) {
            // Windows Condvar::wait_until rounds sub-millisecond waits up to the
            // system timer quantum (~15.6 ms without timeBeginPeriod(1)). Yield
            // until the short sub-ms backoff expires or a producer signals us.
            let deadline = Instant::now() + effective_timeout;
            while !self.signaled.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::yield_now();
            }
        } else {
            self.sleep_until_signaled(Instant::now() + effective_timeout);
        }
        // Entries pushed ahead of the signal are visible from here on.
        let woken = self.signaled.swap(false, Ordering::AcqRel);

        let has_commands = self.has_commands();
        if has_blocked && !woken && !has_commands {
            self.blocked_polls
                .store(polls.saturating_add(1), Ordering::Relaxed);
        } else {
            self.blocked_polls.store(0, Ordering::Relaxed);
        }
        has_commands || has_blocked
    }

    /// Sleeps until signaled, there are commands, or `deadline` passes.
    ///
    /// Loops over spurious condvar wakeups.
    fn sleep_until_signaled(&self, deadline: Instant) {
        let (lock, cvar) = &*self.signal;
        let mut guard = lock.lock();
        self.gpu_waiting.store(true, Ordering::SeqCst);
        // See `signal_new_entries`.
        fence(Ordering::SeqCst);
        while !self.signaled.load(Ordering::Acquire) && !self.has_commands() {
            if cvar.wait_until(&mut guard, deadline).timed_out() {
                break;
            }
        }
        self.gpu_waiting.store(false, Ordering::Release);
    }

    /// Whether there are command buffers of channels that are not blocked.
    fn has_commands(&self) -> bool {
        !self.command_buffer_queue.is_empty() || self.has_ready.load(Ordering::Acquire)
    }

    /// Executes `first` and any command buffers of the same channel that directly
    /// follow it in `queue`, until one of them yields or one of the `blocked`
    /// channels has to be resumed.
    ///
    /// Tiny entries are common, so the channel state is locked once for all of
    /// them. Returns the outcome of the last one that was run, `advanced` meaning
    /// that anything was executed at all.
    ///
    /// A panic costs the rest of the one that caused it, but not those behind it.
    fn run_batch(
        &self,
        first: CommandBuffer,
        force_first_sem: bool,
        queue: &mut VecDeque<CommandBuffer>,
        blocked: &[BlockedChannel],
        scratch_words: &mut Vec<i32>,
        page_cache: &mut LazyPageCache,
    ) -> RunCbOutcome {
        let processor_id = first.processor_id;
        let Some(processor) = self.processor_by_id(processor_id) else {
            return RunCbOutcome::Completed;
        };
        let _waiters = (!blocked.is_empty()).then(|| PublishedWaiters::new(blocked));

        let outcome = contain_panic("command buffer", || {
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

            let mut first_opt = Some(first);
            let mut outcome = RunCbOutcome::Completed;
            processor.with_session(&mut |session| {
                let mut feed = BatchEntryFeed::new(
                    self,
                    processor_id,
                    &processor,
                    first_opt.take().expect("first entry"),
                    force_first_sem,
                    queue,
                    blocked,
                    scratch_words,
                    page_cache,
                );
                session.process_batch(&mut feed);
                outcome = feed.into_outcome();
            });
            outcome
        });
        outcome.unwrap_or_else(|| {
            YIELD_REASON.take();
            self.forget_prev_processor(&processor);
            contain_panic("channel recovery", || processor.recover());
            RunCbOutcome::Completed
        })
    }

    /// Whether the dispatch loop should go on.
    fn is_running(&self) -> bool {
        self.ib_enable && !self.interrupt.load(Ordering::Acquire)
    }

    /// Resumes the `blocked` channels that `pass` applies to and that can go on,
    /// until there are none left. Returns whether any of them progressed.
    ///
    /// What is left of a channel that is not blocked anymore goes to the front of
    /// `ready`: it lags behind the others, and has to get to its next acquire
    /// before they get past that as well.
    fn resume_blocked(
        &self,
        blocked: &mut Vec<BlockedChannel>,
        ready: &mut VecDeque<CommandBuffer>,
        pass: ResumePass,
        scratch_words: &mut Vec<i32>,
        page_cache: &mut LazyPageCache,
    ) -> bool {
        let mut progressed = false;
        let mut idx = 0;
        while idx < blocked.len() && self.is_running() {
            let resume = match pass {
                ResumePass::Urgent => blocked[idx].is_urgent().then_some(false),
                ResumePass::All { stalled } => blocked[idx].resume(stalled && !progressed),
            };
            let Some(force_step) = resume else {
                idx += 1;
                continue;
            };
            if force_step {
                DIAG_SEM_FORCE_STEPS.fetch_add(1, Ordering::Relaxed);
            }

            let mut channel = blocked.remove(idx);
            let Some(front) = channel.pending.pop_front() else {
                continue;
            };
            let advanced = match self.run_batch(
                front,
                force_step,
                &mut channel.pending,
                blocked,
                scratch_words,
                page_cache,
            ) {
                RunCbOutcome::Completed => {
                    while let Some(cb) = channel.pending.pop_back() {
                        ready.push_front(cb);
                    }
                    true
                }
                RunCbOutcome::Yielded {
                    tail,
                    advanced,
                    semaphore,
                } => {
                    channel.block(tail, semaphore);
                    if advanced {
                        channel.blocked_since = Instant::now();
                    }
                    blocked.insert(idx, channel);
                    advanced
                }
            };
            if advanced {
                // It may have released what a channel that was skipped waits for.
                progressed = true;
                idx = 0;
            } else {
                idx += 1;
            }
        }
        progressed
    }

    /// Calls `on_blocked` if it is due, then writes back the GPU counters that are
    /// available, as the `blocked` channels may wait for either.
    ///
    /// It is due once no channel can go on, and from then on after every wait that
    /// was long enough for that to make a difference.
    fn kick_blocked(&self, blocked: &[BlockedChannel], on_blocked: &dyn Fn()) {
        let polls = self.blocked_polls.load(Ordering::Relaxed);
        if polls != 0 && blocked_backoff(polls - 1).is_zero() {
            return;
        }
        contain_panic("flush for blocked channels", on_blocked);
        for channel in blocked.iter().filter(|b| b.semaphore.is_some()) {
            let mm = channel.processor.memory_manager();
            if mm.counter_cache().has_pending_writebacks() {
                contain_panic("counter write-back", || mm.flush_counter_writebacks());
            }
        }
    }

    /// [`Self::dispatch_calls_with_blocked_hook`] for when nothing has to be done
    /// about blocked channels.
    pub fn dispatch_calls(&self, run_deferred: &dyn Fn() -> bool) -> bool {
        self.dispatch_calls_with_blocked_hook(run_deferred, &|| {})
    }

    /// Dispatches all queued command buffers.
    ///
    /// `run_deferred` is called once at the start to execute any pending
    /// deferred actions (typically from `GpuContext::run_deferred_actions`),
    /// and returns whether there were any.
    ///
    /// `on_blocked` is called when all channels with commands left are blocked. What
    /// they wait for may depend on commands that are still held back, so it should
    /// submit those. It is called again now and then while that does not change.
    ///
    /// Returns whether a deferred action ran or any command was executed, i.e.
    /// whether there may be new renderer commands to flush.
    pub fn dispatch_calls_with_blocked_hook(
        &self,
        run_deferred: &dyn Fn() -> bool,
        on_blocked: &dyn Fn(),
    ) -> bool {
        let mut progressed = contain_panic("deferred action", run_deferred).unwrap_or(true);
        if progressed {
            self.blocked_polls.store(0, Ordering::Relaxed);
        }

        let mut blocked = std::mem::take(&mut *self.blocked_channels.lock());
        let mut ready = std::mem::take(&mut *self.pending_ready.lock());
        self.has_ready.store(false, Ordering::Release);
        let mut scratch_words = std::mem::take(&mut *self.scratch_words.lock());
        let mut lazy_page_cache = self
            .lazy_page_cache
            .lock()
            .take()
            .unwrap_or_else(LazyPageCache::new_boxed);

        while self.is_running() {
            while let Some(cb) = self.command_buffer_queue.pop() {
                ready.push_back(cb);
            }

            let mut made_progress = false;

            while self.is_running() {
                // An acquire for equality never succeeds anymore once the semaphore
                // got past the value, so nothing else may run before it. Checked up
                // front, as an interrupt may have come in after the release.
                if !blocked.is_empty() {
                    made_progress |= self.resume_blocked(
                        &mut blocked,
                        &mut ready,
                        ResumePass::Urgent,
                        &mut scratch_words,
                        &mut lazy_page_cache,
                    );
                    if !self.is_running() {
                        break;
                    }
                }

                let Some(cb) = ready.pop_front() else {
                    break;
                };
                let retired = match cb.cb_type {
                    CommandBufferType::Retire(id) => Some(id),
                    CommandBufferType::Prefetch | CommandBufferType::NoPrefetch => None,
                };
                let processor_id = retired.unwrap_or(cb.processor_id);
                // Entries only move over from the front, so that they stay in order.
                if let Some(channel) = blocked.iter_mut().find(|b| b.processor_id == processor_id) {
                    channel.pending.push_back(cb);
                    continue;
                }
                if let Some(id) = retired {
                    self.free_processor(id);
                    continue;
                }
                match self.run_batch(
                    cb,
                    false,
                    &mut ready,
                    &blocked,
                    &mut scratch_words,
                    &mut lazy_page_cache,
                ) {
                    RunCbOutcome::Completed => {
                        made_progress = true;
                    }
                    RunCbOutcome::Yielded {
                        tail,
                        advanced,
                        semaphore,
                    } => {
                        DIAG_SEM_YIELDS.fetch_add(1, Ordering::Relaxed);
                        made_progress |= advanced;
                        if let Some(proc_arc) = self.processor_by_id(tail.processor_id) {
                            blocked.push(BlockedChannel::new(tail, proc_arc, semaphore));
                        }
                    }
                }
            }

            if !blocked.is_empty() {
                // Whatever a semaphore waits for may just have been submitted.
                let stalled = !made_progress && self.command_buffer_queue.is_empty();
                if stalled && self.is_running() {
                    self.kick_blocked(&blocked, on_blocked);
                }
                made_progress |= self.resume_blocked(
                    &mut blocked,
                    &mut ready,
                    ResumePass::All { stalled },
                    &mut scratch_words,
                    &mut lazy_page_cache,
                );
            }

            if made_progress {
                // Reset blocked channels' stall timers whenever ANY channel made
                // progress so `SEMAPHORE_FORCE_TIMEOUT` truly measures 50 ms of
                // device-wide stall rather than penalizing channels waiting during
                // normal multi-channel or shader-compile progress.
                if !blocked.is_empty() {
                    let now = Instant::now();
                    for ch in &mut blocked {
                        ch.blocked_since = now;
                    }
                }
                self.blocked_polls.store(0, Ordering::Relaxed);
                progressed = true;
            }
            if !made_progress && ready.is_empty() && self.command_buffer_queue.is_empty() {
                break;
            }
        }

        self.has_ready.store(!ready.is_empty(), Ordering::Release);
        *self.pending_ready.lock() = ready;
        self.has_blocked
            .store(!blocked.is_empty(), Ordering::Release);
        *self.blocked_channels.lock() = blocked;
        *self.scratch_words.lock() = scratch_words;
        *self.lazy_page_cache.lock() = Some(lazy_page_cache);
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

    /// Physical memory in which every word holds its own address.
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

    #[test]
    fn slots_of_retired_processors_are_reused() {
        let dev = GPFifoDevice::new();
        let kept = MockProcessor::new();
        dev.push_host_command_buffer(kept.clone(), vec![1]);

        // Far more often than there are ids.
        let proc: Arc<dyn FifoProcessor> = MockProcessor::new();
        for _ in 0..70_000 {
            let id = dev.intern_processor(&proc);
            assert_eq!(id, 1);
            dev.retire_processor(id);
            assert_eq!(dev.processor_count(), 2);
            dev.dispatch_calls(&|| false);
            assert_eq!(dev.processor_count(), 1);
            assert_eq!(Arc::strong_count(&proc), 1);
        }
        assert_eq!(dev.intern_processor(&(kept as Arc<dyn FifoProcessor>)), 0);
    }

    #[test]
    fn retired_processors_execute_what_was_queued_before() {
        let dev = GPFifoDevice::new();
        let proc = MockProcessor::new();
        let other = MockProcessor::new();
        let id = dev.intern_processor(&(proc.clone() as Arc<dyn FifoProcessor>));
        for _ in 0..3 {
            dev.push_host_command_buffer(proc.clone(), vec![1]);
            dev.push_host_command_buffer(other.clone(), vec![1]);
        }
        dev.push_host_command_buffer(proc.clone(), vec![1]);
        dev.retire_processor(id);
        // Neither an unknown id nor one that is free already makes a difference.
        dev.retire_processor(id);
        dev.retire_processor(1234);
        assert!(dev.wait_for_commands());
        assert!(dev.dispatch_calls(&|| false));

        assert_eq!(proc.process_count.load(Ordering::SeqCst), 4);
        assert_eq!(other.process_count.load(Ordering::SeqCst), 3);
        assert_eq!(dev.processor_count(), 1);
        assert_eq!(Arc::strong_count(&proc), 1);
        // The next one could have the same address, and is a different channel anyway.
        assert!(dev.prev_channel_processor.lock().is_none());

        dev.retire_processor(1);
        assert!(!dev.dispatch_calls(&|| false), "there is nothing to flush");
        assert_eq!(dev.processor_count(), 0);
    }

    #[test]
    fn a_blocked_processor_is_freed_once_it_is_done() {
        let dev = Arc::new(GPFifoDevice::new());
        let proc = SessionProcessor::new(&dev);
        let other = MockProcessor::new();
        let id = dev.intern_processor(&(proc.clone() as Arc<dyn FifoProcessor>));
        dev.push_host_command_buffer(proc.clone(), vec![1, -1, 2]);
        dev.push_host_command_buffer(proc.clone(), vec![3]);
        dev.retire_processor(id);
        dev.push_host_command_buffer(other.clone(), vec![1]);
        dev.dispatch_calls(&|| false);
        assert_eq!(other.process_count.load(Ordering::SeqCst), 1);
        assert_eq!(dev.processor_count(), 2);

        proc.released.store(true, Ordering::SeqCst);
        dev.dispatch_calls(&|| false);
        assert!(proc.log.lock().ends_with(&["3".into(), "close".into()]));
        assert_eq!(dev.processor_count(), 1);
        assert_eq!(Arc::strong_count(&proc), 1);
    }

    /// Processor that panics on negative words, and logs the others.
    struct FaultyProcessor {
        log: Mutex<Vec<i32>>,
        recoveries: AtomicU32,
        mm: MemoryManager,
    }

    impl FifoProcessor for FaultyProcessor {
        fn memory_manager(&self) -> &MemoryManager {
            &self.mm
        }
        fn force_all_dirty(&self) {}
        fn process(&self, _base_gpu_va: u64, command_buffer: &[i32]) {
            for &word in command_buffer {
                assert!(word >= 0, "malformed command {word}");
                self.log.lock().push(word);
            }
        }
        fn recover(&self) {
            self.recoveries.fetch_add(1, Ordering::SeqCst);
            panic!("not even that works");
        }
    }

    #[test]
    fn a_panic_only_costs_the_command_buffer_that_caused_it() {
        let dev = GPFifoDevice::new();
        let proc = Arc::new(FaultyProcessor {
            log: Mutex::new(Vec::new()),
            recoveries: AtomicU32::new(0),
            mm: MemoryManager::new(Box::new(DummyPhysicalMem)),
        });
        let other = MockProcessor::new();
        dev.push_host_command_buffer(proc.clone(), vec![1]);
        dev.push_host_command_buffer(proc.clone(), vec![2, -1, 3]);
        dev.push_host_command_buffer(proc.clone(), vec![4]);
        dev.push_host_command_buffer(other.clone(), vec![1]);
        dev.push_host_command_buffer(proc.clone(), vec![-1]);
        dev.push_host_command_buffer(proc.clone(), vec![5]);

        assert!(dev.dispatch_calls(&|| panic!("deferred")));
        assert_eq!(*proc.log.lock(), [1, 2, 4, 5]);
        assert_eq!(proc.recoveries.load(Ordering::SeqCst), 2);
        assert_eq!(other.process_count.load(Ordering::SeqCst), 1);
        assert!(!dev.dispatch_calls(&|| false));
    }

    #[test]
    fn a_panic_while_kicking_blocked_channels_loses_none_of_them() {
        let dev = Arc::new(GPFifoDevice::new());
        let proc = SessionProcessor::new(&dev);
        dev.push_host_command_buffer(proc.clone(), vec![-1, 1]);
        dev.dispatch_calls_with_blocked_hook(&|| false, &|| panic!("lost device"));
        proc.released.store(true, Ordering::SeqCst);
        dev.dispatch_calls(&|| false);
        assert!(proc.log.lock().contains(&"1".into()));
        assert!(dev.blocked_channels.lock().is_empty());
    }

    /// Processor that opens sessions of its own, blocks on `-1` words until
    /// released, and interrupts the device on `-2`.
    struct SessionProcessor {
        device: std::sync::Weak<GPFifoDevice>,
        log: Mutex<Vec<String>>,
        released: AtomicBool,
        waiting: AtomicBool,
        submissions: AtomicU32,
        shared_releases: AtomicU32,
        mm: MemoryManager,
    }

    impl SessionProcessor {
        fn new(device: &Arc<GPFifoDevice>) -> Arc<Self> {
            Self::with_memory(device, Box::new(DummyPhysicalMem))
        }

        fn with_memory(
            device: &Arc<GPFifoDevice>,
            physical: Box<dyn PhysicalMemoryOps>,
        ) -> Arc<Self> {
            Arc::new(Self {
                device: Arc::downgrade(device),
                log: Mutex::new(Vec::new()),
                released: AtomicBool::new(false),
                waiting: AtomicBool::new(false),
                submissions: AtomicU32::new(0),
                shared_releases: AtomicU32::new(0),
                mm: MemoryManager::new(physical),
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

        fn begin_submission(&self, _submission: SubmissionSerial) {
            self.submissions.fetch_add(1, Ordering::SeqCst);
        }

        fn release_shared(&self) {
            self.shared_releases.fetch_add(1, Ordering::SeqCst);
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
        dev.signal_new_entries();
        // Resuming a yielded entry does not begin it again.
        dev.push_host_command_buffer(proc.clone(), vec![1, -1, 2]);
        dev.dispatch_calls(&|| false);
        proc.released.store(true, Ordering::SeqCst);
        dev.dispatch_calls(&|| false);
        assert_eq!(proc.submissions.load(Ordering::SeqCst), 3);
    }

    /// Pushes what a `SubmitGpfifo` call does: `entries` entries, maybe with a wait ahead
    /// of them, and an increment behind them.
    fn submit(
        dev: &GPFifoDevice,
        proc: &Arc<SessionProcessor>,
        waits: bool,
        entries: usize,
        increments: bool,
    ) {
        if waits {
            dev.push_host_command_buffer(proc.clone(), vec![1]);
        }
        dev.push_entries(proc.clone(), &vec![0; entries]);
        if increments {
            dev.push_host_command_buffer(proc.clone(), vec![2]);
        }
        dev.signal_new_entries();
    }

    /// Takes everything that was pushed, and returns which submissions it starts.
    fn take_submissions(dev: &GPFifoDevice) -> Vec<Option<SubmissionSerial>> {
        std::iter::from_fn(|| dev.command_buffer_queue.pop())
            .map(|cb| cb.starts_submission)
            .collect()
    }

    #[test]
    fn host_command_buffers_share_the_submission_of_the_entries() {
        let dev = Arc::new(GPFifoDevice::new());
        let proc = SessionProcessor::new(&dev);
        let mut last = SubmissionSerial::next();
        for (waits, increments) in [(false, false), (false, true), (true, false), (true, true)] {
            for entries in [0, 1, 3] {
                // Twice, as the previous one must not make a difference.
                for _ in 0..2 {
                    submit(&dev, &proc, waits, entries, increments);
                    let submissions = take_submissions(&dev);
                    let count = usize::from(waits) + entries + usize::from(increments);
                    assert_eq!(submissions.len(), count);
                    // It is started by the first one, whichever that is.
                    if let Some((first, rest)) = submissions.split_first() {
                        let first = first.expect("starts the submission");
                        assert!(first > last);
                        last = first;
                        assert!(
                            rest.iter().all(Option::is_none),
                            "{waits} {entries} {increments}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn submissions_are_told_apart_by_more_than_the_signal() {
        let dev = Arc::new(GPFifoDevice::new());
        let (proc, other) = (SessionProcessor::new(&dev), SessionProcessor::new(&dev));
        let are_started = || -> Vec<bool> {
            let submissions = take_submissions(&dev);
            submissions.iter().map(Option::is_some).collect()
        };

        dev.push_entries(proc.clone(), &[0]);
        dev.push_entries(proc.clone(), &[0]);
        assert_eq!(are_started(), [true, true]);
        dev.push_host_command_buffer(proc.clone(), vec![1]);
        dev.push_host_command_buffer(proc.clone(), vec![1]);
        assert_eq!(are_started(), [false, true], "just one behind the entries");
        dev.signal_new_entries();

        // Other channels have submissions of their own.
        dev.push_host_command_buffer(proc.clone(), vec![1]);
        dev.push_entries(other, &[0]);
        dev.push_host_command_buffer(proc.clone(), vec![1]);
        assert_eq!(are_started(), [true, true, true]);
        dev.signal_new_entries();

        // As do other threads.
        dev.push_entries(proc.clone(), &[0]);
        std::thread::scope(|scope| {
            scope.spawn(|| dev.push_host_command_buffer(proc.clone(), vec![1]));
        });
        dev.push_host_command_buffer(proc, vec![1]);
        dev.signal_new_entries();
        assert_eq!(are_started(), [true, true, false]);
    }

    /// The host adds the increment to a submission whose entries had all buffers searched
    /// already.
    #[test]
    fn trailing_increment_does_not_invalidate_the_journal() {
        use crate::engine::guest_write_journal::GuestWriteJournal;
        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::memory::BufferCache;
        use crate::memory::buffer::tests_support::make_test_deps;
        use ryujinx_common::configuration::DirtyHacks;

        let dev = Arc::new(GPFifoDevice::new());
        let proc = SessionProcessor::new(&dev);
        let (renderer, phys, buffer_ctx) = make_test_deps(0x1000);
        let cache = BufferCache::new(renderer, phys, buffer_ctx);
        let ctx = GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        );
        let journal = GuestWriteJournal::default();
        let is_search_due = || {
            journal.advance_sequence(&ctx);
            journal.prepare_bda_sync(&ctx, &cache) == ctx.sequence_number()
        };
        assert!(is_search_due());

        for (waits, entries) in [(false, 1), (true, 1), (true, 0), (false, 0)] {
            submit(&dev, &proc, waits, entries, true);
            // Once for what the guest wrote ahead of the call, by whatever comes first.
            let searches: Vec<bool> = take_submissions(&dev)
                .into_iter()
                .map(|submission| {
                    if let Some(submission) = submission {
                        journal.begin_submission(submission);
                    }
                    is_search_due()
                })
                .collect();
            let (first, rest) = searches.split_first().unwrap();
            assert!(*first && !rest.contains(&true), "{waits} {entries}");
        }
    }

    /// Entries of any size have to come out exact, no matter what a previous one
    /// left behind in the shared scratch buffer.
    #[test]
    fn lazily_read_words_do_not_leak_between_entries() {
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
    fn prefetch_words_uses_inline_and_recycled_pool_without_dropping_data() {
        const VA: u64 = 0x10_0000;
        const PA: u64 = 0x100_0000;

        let dev = Arc::new(GPFifoDevice::new());
        let proc = SessionProcessor::with_memory(&dev, Box::new(AddressMem));
        proc.mm.map(PA, VA, 0x2_0000, crate::memory::PteKind::Pitch);
        let push = |offset: u64, count: u64| {
            dev.push_entries(proc.clone(), &[(VA + offset) | count << 42]);
        };
        // Dispatches entries, and returns the words that were processed.
        let dispatch = || {
            dev.dispatch_calls(&|| false);
            let mut log = std::mem::take(&mut *proc.log.lock());
            log.retain(|entry| entry.parse::<i32>().is_ok());
            log
        };
        let words_at = |offset: u64, count: u64| -> Vec<String> {
            (0..count)
                .map(|i| (PA + offset + i * 4).to_string())
                .collect()
        };
        // Takes the only buffer out of the pool, and returns its address.
        let pooled = || {
            assert_eq!(dev.prefetch_pool.len(), 1);
            let buffer = dev.prefetch_pool.pop().unwrap();
            let address = buffer.as_ptr();
            dev.prefetch_pool.push(buffer).unwrap();
            address
        };

        // Small entries have no buffer.
        for count in [0, 1, 15, 16] {
            push(0x100, count);
            let cb = dev.command_buffer_queue.pop().unwrap();
            assert!(matches!(cb.words, Some(PrefetchWords::Inline { .. })));
            dev.command_buffer_queue.push(cb);
            assert_eq!(dispatch(), words_at(0x100, count));
            assert!(dev.prefetch_pool.is_empty());
        }

        // Larger ones hand theirs on, whichever of them is the longer one.
        push(0x200, 100);
        assert_eq!(dispatch(), words_at(0x200, 100));
        let buffer = pooled();
        for (offset, count) in [(0x300, 17), (0x400, 128), (0x500, 40)] {
            push(offset, count);
            assert!(dev.prefetch_pool.is_empty(), "in use by the entry");
            assert_eq!(dispatch(), words_at(offset, count));
            assert_eq!(pooled(), buffer);
        }

        // Those that are too large to be kept leave it alone.
        push(0x600, 4097);
        assert_eq!(pooled(), buffer);
        assert_eq!(dispatch(), words_at(0x600, 4097));
        assert_eq!(pooled(), buffer);
        push(0x700, 4096);
        assert_eq!(dispatch(), words_at(0x700, 4096));
        assert_eq!(dev.prefetch_pool.len(), 1, "grown to the largest size");

        // Entries that are queued at the same time do not share any.
        let expected: Vec<String> = (0..70)
            .flat_map(|i| {
                push(i * 0x100, 20 + i);
                words_at(i * 0x100, 20 + i)
            })
            .collect();
        assert_eq!(dispatch(), expected);
        assert_eq!(dev.prefetch_pool.len(), PREFETCH_POOL_BUFFERS);

        dev.clear_on_stop();
        assert!(dev.prefetch_pool.is_empty());
    }

    #[test]
    fn rest_of_a_yielded_entry_keeps_its_words() {
        /// Four zeros that have to be read lazily.
        const LAZY_ENTRY: u64 = 1 << 63 | 4 << 42;

        // The rest is moved to the front, or small enough to be kept inline.
        for (position, buffers) in [(0, 0), (10, 0), (23, 0), (24, 1), (39, 1)] {
            let dev = Arc::new(GPFifoDevice::new());
            let proc = SessionProcessor::new(&dev);
            let mut words: Vec<i32> = (100..140).collect();
            words[position] = -1;

            dev.push_host_command_buffer(proc.clone(), words.clone());
            dev.push_entries(proc.clone(), &[LAZY_ENTRY]);
            dev.dispatch_calls(&|| false);
            assert_eq!(dev.prefetch_pool.len(), buffers, "blocked at {position}");
            proc.released.store(true, Ordering::SeqCst);
            dev.dispatch_calls(&|| false);
            assert_eq!(dev.prefetch_pool.len(), 1);

            let mut log = std::mem::take(&mut *proc.log.lock());
            log.retain(|entry| entry.parse::<i32>().is_ok());
            words.extend([0; 4]);
            let expected: Vec<String> = words.iter().map(ToString::to_string).collect();
            assert_eq!(log, expected, "blocked at {position}");
        }
    }

    #[test]
    fn lazy_reads_reuse_their_buffer_and_only_release_shared_state_to_flush() {
        /// Four words that have to be read lazily.
        const LAZY_ENTRY: u64 = 1 << 63 | 4 << 42;

        let dev = Arc::new(GPFifoDevice::new());
        let proc = SessionProcessor::new(&dev);

        dev.set_flush_skips(1);
        dev.push_entries(proc.clone(), &[LAZY_ENTRY]);
        dev.dispatch_calls(&|| false);
        assert_eq!(proc.shared_releases.load(Ordering::SeqCst), 0);
        let buffer = dev.scratch_words.lock().as_ptr();
        assert_eq!(dev.scratch_words.lock().len(), 4);

        dev.push_entries(proc.clone(), &[LAZY_ENTRY]);
        dev.dispatch_calls(&|| false);
        assert_eq!(proc.shared_releases.load(Ordering::SeqCst), 1);
        assert_eq!(dev.scratch_words.lock().as_ptr(), buffer);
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

    /// The producer often waits for the GPU thread to catch up, so that nothing but
    /// the last signal can wake it, and signals again just as it goes to sleep.
    #[test]
    fn signal_new_entries_never_loses_wakeup_under_contention() {
        const PUSHES: u32 = 10_000;
        /// Far longer than any thread is preempted for.
        const TIMEOUT: Duration = Duration::from_secs(20);

        let dev = GPFifoDevice::new();
        let proc = MockProcessor::new();
        let timed_out = AtomicBool::new(false);
        let processed = || proc.process_count.load(Ordering::SeqCst);

        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut random = 0x9E37_79B9u32;
                for pushed in 1..=PUSHES {
                    dev.push_host_command_buffer(proc.clone(), vec![1]);
                    dev.signal_new_entries();

                    random ^= random << 13;
                    random ^= random >> 17;
                    random ^= random << 5;
                    if random & 3 != 0 {
                        while processed() < pushed {
                            if timed_out.load(Ordering::SeqCst) {
                                return;
                            }
                            std::thread::yield_now();
                        }
                    }
                    for _ in 0..random >> 8 & 0x1FF {
                        std::hint::spin_loop();
                    }
                    for _ in 0..random >> 4 & 3 {
                        std::thread::yield_now();
                    }
                }
            });

            while processed() < PUSHES {
                let start = Instant::now();
                let has_commands = dev.wait_for_commands_timeout(TIMEOUT);
                // Finds the entry after a lost wakeup as well, but only then.
                if start.elapsed() >= TIMEOUT {
                    timed_out.store(true, Ordering::SeqCst);
                    break;
                }
                if has_commands {
                    dev.dispatch_calls(&|| false);
                }
            }
        });

        assert!(!timed_out.load(Ordering::SeqCst), "lost a wakeup");
        assert_eq!(processed(), PUSHES);
        assert!(!dev.gpu_waiting.load(Ordering::SeqCst));
    }

    /// There may be no entries that would keep the GPU thread from sleeping, as when
    /// it is interrupted to present a frame.
    #[test]
    fn signal_without_entries_is_kept_for_the_next_wait() {
        const TIMEOUT: Duration = Duration::from_secs(20);

        let dev = GPFifoDevice::new();
        std::thread::scope(|scope| {
            // Nothing waits, so there is no need for the lock.
            let guard = dev.signal.0.lock();
            let interrupt = scope.spawn(|| dev.interrupt());
            let start = Instant::now();
            while !interrupt.is_finished() && start.elapsed() < TIMEOUT {
                std::thread::yield_now();
            }
            let finished = interrupt.is_finished();
            drop(guard);
            assert!(finished, "signaling waited for the lock");
        });

        let start = Instant::now();
        assert!(!dev.wait_for_commands_timeout(TIMEOUT));
        assert!(start.elapsed() < TIMEOUT, "slept through the signal");
        assert!(!dev.signaled.load(Ordering::SeqCst), "only once");
    }

    // ------------------------------------------------------------------
    // Cross-channel semaphores, run by the real command processor
    // ------------------------------------------------------------------

    use crate::engine::gpfifo::SecOp;
    use crate::engine::gpfifo::gpfifo_class::GPFifoClass;
    use crate::engine::gpfifo::gpfifo_processor::{GPFifoProcessor, ProcessorContext};
    use crate::synchronization::{HostSyncFlags, SynchronizationManager};
    use ryujinx_graphics_gal::Capabilities;

    /// Address of the semaphore that the producer releases.
    const SEM: i32 = 0x1000;
    /// Address of the semaphore that the consumer releases.
    const ACK: i32 = 0x1004;
    /// Engine method that logs its argument.
    const MARK: i32 = 0x100;
    /// Engine method that interrupts the device.
    const INTERRUPT: i32 = 0x101;
    /// Engine method that submits the next one of [`Guest::arrivals`].
    const SUBMIT: i32 = 0x102;
    /// Engine method that has the GPU write its argument to [`SEM`].
    const GPU_WRITE: i32 = 0x103;
    /// First of the four methods of a 3D class semaphore release.
    const REPORT: i32 = 0x6c0;

    /// Values that the producer releases one after the other.
    const VALUES: std::ops::RangeInclusive<i32> = 0x154..=0x158;

    /// Guest memory shared by all channels.
    struct GuestMem {
        bytes: Mutex<Vec<u8>>,
        /// Written by the GPU, but not in `bytes` before a tracked read of it.
        gpu_writes: Mutex<Vec<(u64, i32)>>,
        tracked_reads: AtomicU32,
    }

    impl GuestMem {
        fn new(size: usize) -> Self {
            Self {
                bytes: Mutex::new(vec![0; size]),
                gpu_writes: Mutex::new(Vec::new()),
                tracked_reads: AtomicU32::new(0),
            }
        }

        fn tracked_reads(&self) -> u32 {
            self.tracked_reads.load(Ordering::SeqCst)
        }
    }

    impl PhysicalMemoryOps for GuestMem {
        fn read(&self, pa: u64, data: &mut [u8]) {
            let pa = pa as usize;
            data.copy_from_slice(&self.bytes.lock()[pa..pa + data.len()]);
        }
        fn read_tracked(&self, pa: u64, data: &mut [u8]) {
            self.tracked_reads.fetch_add(1, Ordering::SeqCst);
            let end = pa + data.len() as u64;
            self.gpu_writes.lock().retain(|&(address, value)| {
                let read = address < end && pa < address + 4;
                if read {
                    self.write(address, &value.to_le_bytes());
                }
                !read
            });
            self.read(pa, data);
        }
        fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
            let mut data = vec![0; size];
            self.read(pa, &mut data);
            data
        }
        fn write(&self, pa: u64, data: &[u8]) {
            let pa = pa as usize;
            self.bytes.lock()[pa..pa + data.len()].copy_from_slice(data);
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

    /// Everything that the channels of a test have in common.
    struct Guest {
        device: GPFifoDevice,
        mem: Arc<GuestMem>,
        sync: SynchronizationManager,
        /// Channel and argument of every [`MARK`].
        log: Mutex<Vec<(&'static str, i32)>>,
        arrivals: Mutex<VecDeque<(Arc<GuestChannel>, Vec<i32>)>>,
    }

    impl Guest {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                device: GPFifoDevice::new(),
                mem: Arc::new(GuestMem::new(0x2000)),
                sync: SynchronizationManager::new(),
                log: Mutex::new(Vec::new()),
                arrivals: Mutex::new(VecDeque::new()),
            })
        }

        fn dispatch(&self) -> bool {
            self.device.dispatch_calls(&|| false)
        }

        fn dispatch_with(&self, on_blocked: &dyn Fn()) -> bool {
            self.device
                .dispatch_calls_with_blocked_hook(&|| false, on_blocked)
        }

        fn blocked_polls(&self) -> u32 {
            self.device.blocked_polls.load(Ordering::SeqCst)
        }
    }

    /// Engines of a [`GuestChannel`].
    struct GuestEngines {
        name: &'static str,
        guest: Arc<Guest>,
        mm: MemoryManager,
        caps: Capabilities,
        report: Mutex<[i32; 3]>,
    }

    impl ProcessorContext for GuestEngines {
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
            &self.guest.sync
        }
        fn create_host_sync_if_needed(&self, _flags: HostSyncFlags) {}
        fn advance_sequence(&self) {}
        fn pipeline_barrier(&self) {}
        fn pipeline_command_buffer_barrier(&self) {}
        fn refresh_modified_textures(&self) {}
        fn set_flush_skips(&self, count: i32) {
            self.guest.device.set_flush_skips(count);
        }
        fn write_subchannel(
            &self,
            _subchannel: i32,
            byte_offset: i32,
            argument: i32,
            _fifo_class: &mut GPFifoClass,
        ) {
            const REPORT_LAST: i32 = REPORT + 3;
            match byte_offset / 4 {
                MARK => self.guest.log.lock().push((self.name, argument)),
                INTERRUPT => self.guest.device.interrupt(),
                GPU_WRITE => {
                    let write = (SEM as u64, argument);
                    self.guest.mem.gpu_writes.lock().push(write);
                }
                SUBMIT => {
                    let arrival = self.guest.arrivals.lock().pop_front();
                    if let Some((channel, words)) = arrival {
                        channel.push(words);
                    }
                }
                REPORT_LAST => {
                    let [_, address, payload] = *self.report.lock();
                    // SAFETY: The address is mapped by `GuestChannel::new`.
                    unsafe { self.mm.write_val(address as u64, payload) };
                }
                method if (REPORT..REPORT_LAST).contains(&method) => {
                    self.report.lock()[(method - REPORT) as usize] = argument;
                }
                method => panic!("unexpected method {method:#x}"),
            }
        }
        fn load_inline_data(&self, _subchannel: i32, _data: &[i32]) {}
        fn constant_buffer_update(&self, _data: &[i32]) {}
        fn flush_ubo_dirty(&self) {}
        fn perform_deferred_draws(&self) {}
        fn set_shadow_ram_control(&self, _control: i32) {}
        fn force_all_dirty(&self) {}
        fn execute_macro(&self, _subchannel: i32, _index: usize, _fifo_class: &mut GPFifoClass) {}
    }

    /// Channel with a real command processor.
    struct GuestChannel {
        engines: GuestEngines,
        processor: Mutex<GPFifoProcessor>,
        sessions: AtomicU32,
        switches: AtomicU32,
        /// Number of times the device made it step past a semaphore.
        forced: AtomicU32,
    }

    impl GuestChannel {
        fn new(guest: &Arc<Guest>, name: &'static str) -> Arc<Self> {
            let mm = MemoryManager::new(Box::new(Arc::clone(&guest.mem)));
            mm.map(0x1000, 0x1000, 0x1000, crate::memory::PteKind::Pitch);
            Arc::new(Self {
                engines: GuestEngines {
                    name,
                    guest: Arc::clone(guest),
                    mm,
                    caps: Capabilities::default(),
                    report: Mutex::new([0; 3]),
                },
                processor: Mutex::new(GPFifoProcessor::new()),
                sessions: AtomicU32::new(0),
                switches: AtomicU32::new(0),
                forced: AtomicU32::new(0),
            })
        }

        /// Submits a command buffer made of several commands.
        fn push(self: &Arc<Self>, words: Vec<i32>) {
            let processor: Arc<dyn FifoProcessor> = Arc::<Self>::clone(self);
            self.engines
                .guest
                .device
                .push_host_command_buffer(processor, words);
        }

        fn forced(&self) -> u32 {
            self.forced.load(Ordering::SeqCst)
        }
        fn sessions(&self) -> u32 {
            self.sessions.load(Ordering::SeqCst)
        }
        fn switches(&self) -> u32 {
            self.switches.load(Ordering::SeqCst)
        }
    }

    impl FifoSession for GuestChannel {
        fn process_yieldable(
            &self,
            base_gpu_va: u64,
            command_buffer: &[i32],
            force_first_sem: bool,
        ) -> Option<usize> {
            if force_first_sem {
                self.forced.fetch_add(1, Ordering::SeqCst);
            }
            self.processor.lock().process_yieldable(
                base_gpu_va,
                command_buffer,
                &self.engines,
                force_first_sem,
            )
        }
    }

    impl FifoProcessor for GuestChannel {
        fn memory_manager(&self) -> &MemoryManager {
            &self.engines.mm
        }
        fn force_all_dirty(&self) {
            self.switches.fetch_add(1, Ordering::SeqCst);
        }
        fn process(&self, _base_gpu_va: u64, _command_buffer: &[i32]) {
            unreachable!("processed through sessions");
        }
        fn with_session(&self, run: &mut dyn FnMut(&dyn FifoSession)) {
            self.sessions.fetch_add(1, Ordering::SeqCst);
            run(self);
        }
        fn is_waiting_on_syncpoint(&self) -> bool {
            self.processor
                .lock()
                .is_waiting_on_syncpoint(&self.engines.guest.sync)
        }
    }

    /// Writes `args` to consecutive methods.
    fn methods<const N: usize>(first: i32, args: [i32; N]) -> Vec<i32> {
        let header = (SecOp::IncMethod as i32) << 29 | (N as i32) << 16 | first;
        std::iter::once(header).chain(args).collect()
    }
    fn mark(value: i32) -> Vec<i32> {
        methods(MARK, [value])
    }
    /// Legacy acquire that waits for the semaphore to equal `value`.
    fn acquire(address: i32, value: i32) -> Vec<i32> {
        methods(0x10 / 4, [0, address, value, 1])
    }
    fn release(address: i32, value: i32) -> Vec<i32> {
        methods(0x10 / 4, [0, address, value, 2 | 1 << 24])
    }
    fn ampere_acquire(address: i32, value: i32) -> Vec<i32> {
        methods(0x5c / 4, [address, 0, value, 0, 0])
    }
    fn ampere_release(address: i32, value: i32) -> Vec<i32> {
        methods(0x5c / 4, [address, 0, value, 0, 1])
    }
    /// Release by the 3D class.
    fn engine_release(address: i32, value: i32) -> Vec<i32> {
        methods(REPORT, [0, address, value, 0])
    }

    /// Asserts that the consumer saw each of `VALUES` before the next one was
    /// released, and without having been forced to go on.
    fn assert_lockstep(guest: &Guest, producer: &GuestChannel, consumer: &GuestChannel) {
        let expected: Vec<_> = VALUES
            .flat_map(|value| [("producer", value), ("consumer", value)])
            .collect();
        assert_eq!(*guest.log.lock(), expected);
        assert_eq!(producer.forced(), 0);
        assert_eq!(consumer.forced(), 0);
        assert!(guest.device.blocked_channels.lock().is_empty());
        assert!(guest.device.pending_ready.lock().is_empty());
    }

    /// The consumer waits for the first one of several values that the producer
    /// already queued releases of.
    #[test]
    fn equality_acquire_resumes_before_the_next_queued_release() {
        // A preempted test thread says nothing about the scheduling.
        let fastest = (0..5)
            .map(|_| {
                let guest = Guest::new();
                let producer = GuestChannel::new(&guest, "producer");
                let consumer = GuestChannel::new(&guest, "consumer");
                consumer.push([acquire(SEM, 0x154), mark(0x154)].concat());
                for value in VALUES {
                    producer.push([mark(value), release(SEM, value)].concat());
                }

                let start = Instant::now();
                assert!(guest.dispatch());
                let elapsed = start.elapsed();

                assert_eq!(
                    *guest.log.lock(),
                    [
                        ("producer", 0x154),
                        ("consumer", 0x154),
                        ("producer", 0x155),
                        ("producer", 0x156),
                        ("producer", 0x157),
                        ("producer", 0x158),
                    ]
                );
                assert_eq!(consumer.forced(), 0);
                assert!(guest.device.blocked_channels.lock().is_empty());
                assert_eq!(producer.sessions(), 2, "batches again once it is alone");
                elapsed
            })
            .min()
            .unwrap();
        assert!(fastest < Duration::from_millis(5), "took {fastest:?}");
    }

    /// Like above, but each release is only submitted while the previous one runs.
    #[test]
    fn equality_acquire_resumes_before_a_newly_submitted_release() {
        let guest = Guest::new();
        let producer = GuestChannel::new(&guest, "producer");
        let consumer = GuestChannel::new(&guest, "consumer");
        for value in VALUES {
            consumer.push([acquire(SEM, value), mark(value)].concat());
            guest.arrivals.lock().push_back((
                Arc::clone(&producer),
                [methods(SUBMIT, [0]), mark(value), release(SEM, value)].concat(),
            ));
        }
        let (_, first) = guest.arrivals.lock().pop_front().unwrap();
        producer.push(first);

        assert!(guest.dispatch());
        assert_lockstep(&guest, &producer, &consumer);
    }

    /// A consumer that is behind gets to its next acquire before the producer goes
    /// on, no matter how the commands are split into entries.
    #[test]
    fn equality_acquires_keep_up_with_every_kind_of_release() {
        type Command = fn(i32, i32) -> Vec<i32>;
        let kinds: [(&str, Command, Command); 3] = [
            ("legacy", acquire, release),
            ("ampere", ampere_acquire, ampere_release),
            ("engine", acquire, engine_release),
        ];
        for (kind, acquire, release) in kinds {
            for producer_entries in [1, 5] {
                for consumer_entries in [1, 5] {
                    println!("{kind}, {producer_entries} and {consumer_entries} entries");
                    let guest = Guest::new();
                    let producer = GuestChannel::new(&guest, "producer");
                    let consumer = GuestChannel::new(&guest, "consumer");
                    let acquires: Vec<_> = VALUES
                        .map(|value| [acquire(SEM, value), mark(value)].concat())
                        .collect();
                    let releases: Vec<_> = VALUES
                        .map(|value| [mark(value), release(SEM, value)].concat())
                        .collect();
                    for entry in acquires.chunks(5 / consumer_entries) {
                        consumer.push(entry.concat());
                    }
                    for entry in releases.chunks(5 / producer_entries) {
                        producer.push(entry.concat());
                    }

                    assert!(guest.dispatch());
                    assert_lockstep(&guest, &producer, &consumer);
                }
            }
        }
    }

    /// Both channels block on each other in turns.
    #[test]
    fn channels_can_wait_for_each_other() {
        let guest = Guest::new();
        let producer = GuestChannel::new(&guest, "producer");
        let consumer = GuestChannel::new(&guest, "consumer");
        for value in VALUES {
            producer.push([mark(value), release(SEM, value)].concat());
            producer.push(acquire(ACK, value));
            consumer.push([acquire(SEM, value), mark(value)].concat());
            consumer.push(release(ACK, value));
        }

        assert!(guest.dispatch());
        assert_lockstep(&guest, &producer, &consumer);
    }

    #[test]
    fn a_release_resumes_every_channel_waiting_for_it() {
        let guest = Guest::new();
        let producer = GuestChannel::new(&guest, "producer");
        let consumers = ["a", "b", "c"].map(|name| GuestChannel::new(&guest, name));
        for value in VALUES {
            for consumer in &consumers {
                consumer.push([acquire(SEM, value), mark(value)].concat());
            }
        }
        producer.push(VALUES.flat_map(|value| release(SEM, value)).collect());

        assert!(guest.dispatch());
        let mut log = guest.log.lock().clone();
        assert!(log.is_sorted_by_key(|&(_, value)| value), "{log:?}");
        log.sort_unstable();
        log.dedup();
        assert_eq!(log.len(), 15);
        assert!(consumers.iter().all(|consumer| consumer.forced() == 0));
    }

    /// The producer must not go on first when dispatching continues after having
    /// been interrupted between a release and the acquire waiting for it.
    #[test]
    fn interrupt_does_not_let_the_producer_get_ahead() {
        let guest = Guest::new();
        let producer = GuestChannel::new(&guest, "producer");
        let consumer = GuestChannel::new(&guest, "consumer");
        for value in VALUES {
            consumer.push([acquire(SEM, value), mark(value)].concat());
        }
        for value in VALUES {
            producer.push([methods(INTERRUPT, [0]), mark(value), release(SEM, value)].concat());
        }

        for _ in 0..=VALUES.count() {
            guest.dispatch();
        }
        assert_lockstep(&guest, &producer, &consumer);
    }

    #[test]
    fn entries_of_a_blocked_channel_stay_in_order_across_an_interrupt() {
        let guest = Guest::new();
        let producer = GuestChannel::new(&guest, "producer");
        let consumer = GuestChannel::new(&guest, "consumer");
        consumer.push(acquire(SEM, 0x154));
        producer.push(methods(INTERRUPT, [0]));
        consumer.push(mark(1));
        guest.dispatch();
        assert_eq!(*guest.log.lock(), []);

        consumer.push(mark(2));
        producer.push(release(SEM, 0x154));
        consumer.push(mark(3));
        guest.dispatch();
        assert_eq!(
            *guest.log.lock(),
            [("consumer", 1), ("consumer", 2), ("consumer", 3)]
        );
    }

    #[test]
    fn releases_are_batched_unless_a_channel_waits_for_them() {
        let guest = Guest::new();
        let producer = GuestChannel::new(&guest, "producer");
        let consumer = GuestChannel::new(&guest, "consumer");
        for value in VALUES {
            producer.push(release(SEM, value));
        }
        assert!(guest.dispatch());
        assert_eq!((producer.sessions(), producer.switches()), (1, 1));

        // Blocked on a value that is not released.
        consumer.push(acquire(SEM, 0x999));
        for value in VALUES {
            producer.push(release(SEM, value));
        }
        assert!(guest.dispatch());
        assert_eq!((producer.sessions(), producer.switches()), (2, 2));
        assert_eq!((consumer.sessions(), consumer.switches()), (1, 1));

        assert!(!guest.dispatch());
        assert_eq!(consumer.sessions(), 1, "not resumed for nothing");
    }

    /// A syncpoint stays reached, so waiting for one does not break up batches.
    #[test]
    fn syncpoint_wait_resumes_after_the_batch_that_reached_it() {
        let guest = Guest::new();
        let producer = GuestChannel::new(&guest, "producer");
        let consumer = GuestChannel::new(&guest, "consumer");
        consumer.push([methods(0x70 / 4, [1, 5 << 8]), mark(0)].concat());
        for value in 1..=3 {
            producer.push([methods(0x70 / 4, [0, 5 << 8 | 1]), mark(value)].concat());
        }

        assert!(guest.dispatch());
        assert_eq!(
            *guest.log.lock(),
            [
                ("producer", 1),
                ("producer", 2),
                ("producer", 3),
                ("consumer", 0)
            ]
        );
        assert_eq!((producer.sessions(), consumer.sessions()), (1, 2));
    }

    #[test]
    fn acquire_that_never_succeeds_is_stepped_past_after_the_timeout() {
        let guest = Guest::new();
        let consumer = GuestChannel::new(&guest, "consumer");
        guest.mem.write(SEM as u64, &0x158i32.to_le_bytes());
        consumer.push([acquire(SEM, 0x154), mark(1), acquire(SEM, 0x158), mark(2)].concat());
        guest.dispatch();
        assert_eq!(*guest.log.lock(), []);
        assert_eq!(consumer.forced(), 0);

        guest.device.blocked_channels.lock()[0].blocked_since = Instant::now()
            .checked_sub(Duration::from_millis(50))
            .expect("host uptime exceeds the timeout");
        assert!(guest.dispatch());
        assert_eq!(*guest.log.lock(), [("consumer", 1), ("consumer", 2)]);
        assert_eq!(consumer.forced(), 1);
    }

    #[test]
    fn on_blocked_can_have_the_semaphore_released() {
        for acquire in [acquire, ampere_acquire] {
            let guest = Guest::new();
            let consumer = GuestChannel::new(&guest, "consumer");
            consumer.push([acquire(SEM, 0x154), mark(1)].concat());

            let calls = Cell::new(0);
            assert!(guest.dispatch_with(&|| {
                calls.set(calls.get() + 1);
                guest.mem.write(SEM as u64, &0x154i32.to_le_bytes());
            }));
            assert_eq!(calls.get(), 1);
            assert_eq!(*guest.log.lock(), [("consumer", 1)]);
            assert_eq!(consumer.forced(), 0);
            assert!(guest.device.blocked_channels.lock().is_empty());
        }
    }

    #[test]
    fn on_blocked_is_not_called_while_channels_progress() {
        let guest = Guest::new();
        let producer = GuestChannel::new(&guest, "producer");
        let consumer = GuestChannel::new(&guest, "consumer");
        let unexpected = || panic!("no channel stays blocked");

        guest.dispatch_with(&unexpected);
        for value in VALUES {
            consumer.push([acquire(SEM, value), mark(value)].concat());
            producer.push([mark(value), release(SEM, value)].concat());
        }
        assert!(guest.dispatch_with(&unexpected));
        assert_lockstep(&guest, &producer, &consumer);
    }

    /// The renderer is not flooded with commands by polling.
    #[test]
    fn on_blocked_is_repeated_after_longer_waits_only() {
        let guest = Guest::new();
        let consumer = GuestChannel::new(&guest, "consumer");
        consumer.push(acquire(SEM, 0x154));

        let calls = Cell::new(0);
        let on_blocked = || calls.set(calls.get() + 1);
        guest.dispatch_with(&on_blocked);
        let mut after_each_poll = vec![calls.get()];
        for _ in 0..6 {
            assert!(guest.device.wait_for_commands());
            guest.dispatch_with(&on_blocked);
            after_each_poll.push(calls.get());
        }
        assert_eq!(after_each_poll, [1, 1, 2, 3, 4, 5, 6]);

        // Something happened, so there may be new commands to submit.
        guest.device.signal_new_entries();
        assert!(guest.device.wait_for_commands());
        guest.dispatch_with(&on_blocked);
        assert_eq!(calls.get(), 7);
    }

    /// The release takes a few polls to arrive, like the result of a GPU query.
    #[test]
    fn late_release_is_noticed_well_before_the_timeout() {
        // A preempted test thread says nothing about the polling.
        let fastest = (0..5)
            .map(|_| {
                let guest = Guest::new();
                let consumer = GuestChannel::new(&guest, "consumer");
                consumer.push([acquire(SEM, 0x154), mark(1)].concat());

                let calls = Cell::new(0);
                let start = Instant::now();
                while guest.log.lock().is_empty() {
                    assert!(guest.device.wait_for_commands());
                    guest.dispatch_with(&|| {
                        calls.set(calls.get() + 1);
                        if calls.get() == 3 {
                            guest.mem.write(SEM as u64, &0x154i32.to_le_bytes());
                        }
                    });
                }
                (start.elapsed(), consumer.forced())
            })
            .min()
            .unwrap();
        assert!(fastest.0 < Duration::from_millis(10), "took {fastest:?}");
        assert_eq!(fastest.1, 0);
    }

    #[test]
    fn backoff_grows_while_nothing_happens_and_starts_over_otherwise() {
        assert!(BLOCKED_BACKOFF.is_sorted());
        assert_eq!(blocked_backoff(0), Duration::ZERO);
        assert_eq!(blocked_backoff(u32::MAX), Duration::from_millis(1));

        let guest = Guest::new();
        let producer = GuestChannel::new(&guest, "producer");
        let consumer = GuestChannel::new(&guest, "consumer");
        let poll = |times: u32| {
            for _ in 0..times {
                assert!(guest.device.wait_for_commands());
                guest.dispatch();
            }
        };
        consumer.push(acquire(SEM, 0x154));
        guest.dispatch();
        // Exercise the full 4-step backoff ramp (0, 50us, 200us, 1ms) plus
        // repeated saturation without exceeding the 50ms force-step deadline on
        // Windows hosts with default 15.6ms timer granularity.
        poll(4);
        assert_eq!(guest.blocked_polls(), 4);
        for _ in 0..2 {
            assert!(guest.device.wait_for_commands_timeout(Duration::ZERO));
            guest.dispatch();
        }
        assert_eq!(guest.blocked_polls(), 6);

        // A wakeup without commands, as from a syncpoint.
        guest.device.signal_new_entries();
        poll(1);
        assert_eq!(guest.blocked_polls(), 0);

        // Commands, even if they are only found out about in between.
        poll(3);
        producer.push(mark(1));
        assert!(guest.device.wait_for_commands());
        assert_eq!(guest.blocked_polls(), 0);
        guest.dispatch();
        poll(3);
        producer.push(mark(2));
        guest.dispatch();
        assert_eq!(guest.blocked_polls(), 0);

        // It does not matter anymore once nothing is blocked.
        poll(3);
        producer.push(release(SEM, 0x154));
        guest.dispatch();
        assert_eq!(guest.blocked_polls(), 0);
        assert!(!guest.device.wait_for_commands());
        assert_eq!(guest.blocked_polls(), 0);
    }

    #[test]
    fn first_look_at_a_blocked_channel_does_not_wait() {
        let guest = Guest::new();
        let consumer = GuestChannel::new(&guest, "consumer");
        consumer.push(acquire(SEM, 0x154));
        guest.dispatch();

        let fastest = (0..20)
            .map(|_| {
                guest.device.blocked_polls.store(0, Ordering::SeqCst);
                let start = Instant::now();
                assert!(guest.device.wait_for_commands());
                start.elapsed()
            })
            .min()
            .unwrap();
        assert!(fastest < Duration::from_micros(500), "took {fastest:?}");
    }

    #[test]
    fn acquire_of_a_gpu_written_semaphore_does_not_yield() {
        for acquire in [acquire, ampere_acquire] {
            let guest = Guest::new();
            let producer = GuestChannel::new(&guest, "producer");
            let consumer = GuestChannel::new(&guest, "consumer");
            producer.push(methods(GPU_WRITE, [0x154]));
            consumer.push([acquire(SEM, 0x154), mark(1)].concat());
            // Guest memory has the value now.
            consumer.push([acquire(SEM, 0x154), mark(2)].concat());

            assert!(guest.dispatch());
            assert_eq!(*guest.log.lock(), [("consumer", 1), ("consumer", 2)]);
            assert_eq!(consumer.sessions(), 1);
            assert_eq!(guest.mem.tracked_reads(), 1);
        }
    }

    /// The GPU only writes the semaphore once the channel is blocked on it.
    #[test]
    fn blocked_channel_notices_a_gpu_written_semaphore() {
        for acquire in [acquire, ampere_acquire] {
            let guest = Guest::new();
            let producer = GuestChannel::new(&guest, "producer");
            let consumer = GuestChannel::new(&guest, "consumer");
            consumer.push([acquire(SEM, 0x154), mark(1)].concat());
            producer.push([methods(GPU_WRITE, [0x154]), mark(2)].concat());

            assert!(guest.dispatch());
            assert_eq!(*guest.log.lock(), [("producer", 2), ("consumer", 1)]);
            assert_eq!(consumer.forced(), 0);
        }
    }

    #[test]
    fn semaphores_released_by_commands_are_not_read_back() {
        for (acquire, release) in [
            (
                acquire as fn(i32, i32) -> Vec<i32>,
                release as fn(_, _) -> _,
            ),
            (ampere_acquire, ampere_release),
        ] {
            let guest = Guest::new();
            let producer = GuestChannel::new(&guest, "producer");
            let consumer = GuestChannel::new(&guest, "consumer");
            producer.push(release(SEM, 0x154));
            consumer.push([acquire(SEM, 0x154), mark(1)].concat());
            assert!(guest.dispatch());
            assert_eq!(guest.mem.tracked_reads(), 0);

            // Once before yielding, but not again while the producer goes on.
            consumer.push([acquire(SEM, 0x156), mark(2)].concat());
            producer.push([release(SEM, 0x155), release(SEM, 0x156)].concat());
            assert!(guest.dispatch());
            assert_eq!(guest.mem.tracked_reads(), 1);
            assert_eq!(*guest.log.lock(), [("consumer", 1), ("consumer", 2)]);
        }
    }

    #[test]
    fn copy_words_from_backing_ptr_4x_unroll_matches_all_lengths_and_alignments() {
        #[repr(align(16))]
        struct AlignedBacking([u32; 48]);

        let mut backing = AlignedBacking([0u32; 48]);
        for (i, slot) in backing.0.iter_mut().enumerate() {
            let val = 0x8000_0001_u32.wrapping_add((i as u32).wrapping_mul(0x0102_0305));
            *slot = val.to_le();
        }
        let base_addr = backing.0.as_ptr() as usize;

        for start_word in [0usize, 1usize] {
            let ptr_addr = base_addr + start_word * 4;
            for len in 0..=40usize {
                let mut dst = vec![-1i32; len];
                // SAFETY: `backing.0` holds 48 4-byte-aligned words, so
                // `start_word + len <= 41 <= 48` stays strictly in bounds.
                unsafe {
                    BatchEntryFeed::copy_words_from_backing_ptr(ptr_addr, &mut dst, false);
                }
                let expected: Vec<i32> = backing.0[start_word..start_word + len]
                    .iter()
                    .map(|&w| u32::from_le(w) as i32)
                    .collect();
                assert_eq!(
                    dst, expected,
                    "mismatch for start_word={start_word} len={len}"
                );
            }
        }
    }

    #[test]
    fn try_advance_sub0_step_same_page_coalesces_contiguous_micro_entries_identically() {
        use crate::memory::PteKind;
        use crate::memory::memory_manager::PhysicalMemoryOps;
        use std::sync::Arc;

        #[repr(align(4096))]
        struct AlignedPage([u32; 1024]);

        struct TestBackingMem(Arc<AlignedPage>);
        impl PhysicalMemoryOps for TestBackingMem {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let start = usize::try_from(pa).expect("pa fits");
                // SAFETY: `AlignedPage` is 4096 bytes of initialized `u32`s.
                let bytes =
                    unsafe { std::slice::from_raw_parts(self.0.0.as_ptr().cast::<u8>(), 4096) };
                data.copy_from_slice(&bytes[start..start + data.len()]);
            }
            fn read_tracked(&self, pa: u64, data: &mut [u8]) {
                self.read(pa, data);
            }
            fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut v = vec![0u8; size];
                self.read(pa, &mut v);
                v
            }
            fn write(&self, _pa: u64, _data: &[u8]) {}
            fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
            fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
            fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
                true
            }
            fn is_mapped(&self, _pa: u64) -> bool {
                true
            }
            fn backing_host_info(&self) -> Option<(usize, usize)> {
                Some((self.0.0.as_ptr() as usize, 4096))
            }
        }

        struct DummyProc {
            mm: Arc<MemoryManager>,
        }
        impl FifoProcessor for DummyProc {
            fn memory_manager(&self) -> &MemoryManager {
                &self.mm
            }
            fn process(&self, _base_gpu_va: u64, _words: &[i32]) {}
            fn force_all_dirty(&self) {}
        }

        let mut page = Box::new(AlignedPage([0u32; 1024]));
        for (i, slot) in page.0.iter_mut().enumerate() {
            *slot = (0xA000_0000_u32 + i as u32).to_le();
        }
        let page_arc: Arc<AlignedPage> = Arc::from(page);
        let host_page_ptr = page_arc.0.as_ptr() as usize;

        let mm = Arc::new(MemoryManager::new(Box::new(TestBackingMem(Arc::clone(
            &page_arc,
        )))));
        const VA_PAGE: u64 = 0x10_0000;
        mm.map(0, VA_PAGE, 0x1000, PteKind::Pitch);
        let proc: Arc<dyn FifoProcessor> = Arc::new(DummyProc { mm });

        let mut device = GPFifoDevice::new();
        device.ib_enable = true;

        // Enqueue:
        //  - 4 contiguous 8-word micro-entries at VA_PAGE + 0x00..0x80 (32 words -> coalesced into 1)
        //  - 1 non-contiguous entry at VA_PAGE + 0x100 (4 words -> stops coalescing)
        //  - 1 entry with `starts_submission = Some(...)` at VA_PAGE + 0x110 (stops coalescing)
        //  - 2 entries totaling > 128 words at VA_PAGE + 0x200 (100 + 40 -> cap at 128 stops 2nd)
        let make_lazy = |addr: u64, count: u32, starts: Option<SubmissionSerial>| CommandBuffer {
            processor_id: 0,
            cb_type: CommandBufferType::Prefetch,
            words: None,
            entry_address: addr,
            entry_count: count,
            starts_submission: starts,
        };
        let mut queue = VecDeque::from([
            make_lazy(VA_PAGE, 8, None),
            make_lazy(VA_PAGE + 32, 8, None),
            make_lazy(VA_PAGE + 64, 8, None),
            make_lazy(VA_PAGE + 96, 8, None),
            make_lazy(VA_PAGE + 0x100, 4, None),
            make_lazy(VA_PAGE + 0x110, 4, Some(SubmissionSerial::next())),
            make_lazy(VA_PAGE + 0x200, 100, None),
            make_lazy(VA_PAGE + 0x200 + 400, 40, None),
            make_lazy(VA_PAGE + 0x200 + 560, 900, None),
        ]);
        let mut scratch = Vec::new();
        let mut page_cache = LazyPageCache::new_boxed();
        let dummy_first = make_lazy(VA_PAGE, 0, None);
        let mut feed = BatchEntryFeed::new(
            &device,
            0,
            &proc,
            dummy_first,
            false,
            &mut queue,
            &[],
            &mut scratch,
            &mut page_cache,
        );
        feed.pending_first = None;

        // Place VA_PAGE in way 1 of its 8×2-way set (`((VA_PAGE >> 12) & 7) * 2 + 1 = 1`).
        let mut cached_pages = [(u64::MAX, 0usize); BURST_PB_CLEAN_PAGES];
        let way1 = ((((VA_PAGE >> 12) as usize) & 7) << 1) + 1;
        cached_pages[way1] = (VA_PAGE, host_page_ptr);

        // First advance coalesces all 4 contiguous 8-word micro-entries into one 32-word fill.
        assert_eq!(
            feed.try_advance_sub0_step_same_page(false, 0, &cached_pages),
            Sub0AdvanceStep::AdvancedSamePage(way1 as u8)
        );
        let (addr0, words0) = feed.current_words();
        assert_eq!(addr0, VA_PAGE);
        assert_eq!(words0.len(), 32);
        let expected0: Vec<i32> = (0..32u32).map(|i| (0xA000_0000_u32 + i) as i32).collect();
        assert_eq!(words0, expected0.as_slice());
        assert_eq!(feed.entries_in_window, 4);
        assert_eq!(feed.words_in_window, 32);

        // Next advance picks up the non-contiguous 4-word entry at +0x100 and
        // stops before the `starts_submission.is_some()` entry at +0x110.
        assert_eq!(
            feed.try_advance_sub0_step_same_page(false, 0, &cached_pages),
            Sub0AdvanceStep::AdvancedSamePage(way1 as u8)
        );
        let (addr1, words1) = feed.current_words();
        assert_eq!(addr1, VA_PAGE + 0x100);
        assert_eq!(words1.len(), 4);
        let expected1: Vec<i32> = (64..68u32).map(|i| (0xA000_0000_u32 + i) as i32).collect();
        assert_eq!(words1, expected1.as_slice());

        // `starts_submission.is_some()` entry refuses sub0 fast advance.
        assert!(matches!(
            feed.try_advance_sub0_step_same_page(false, 0, &cached_pages),
            Sub0AdvanceStep::Stop
        ));
        let _ = feed.queue.pop_front();

        // 100-word + 40-word entries coalesce within the 1024-word cap (`140 <= 1024`),
        // while adding the trailing 900-word entry (`1040 > 1024`) stays queued.
        assert_eq!(
            feed.try_advance_sub0_step_same_page(false, 0, &cached_pages),
            Sub0AdvanceStep::AdvancedSamePage(way1 as u8)
        );
        let (addr2, words2) = feed.current_words();
        assert_eq!(addr2, VA_PAGE + 0x200);
        assert_eq!(words2.len(), 140);
        assert_eq!(feed.queue.len(), 1);

        // Verify `CommandBufferType::NoPrefetch` entries are never coalesced as
        // either head or tail, and that yielding mid-entry restores unstarted
        // coalesced entries onto `queue` as lazy (`words: None`).
        feed.queue.clear();
        feed.entries_in_window = 0;
        feed.words_in_window = 0;
        let make_noprefetch = |addr: u64, count: u32| CommandBuffer {
            processor_id: 0,
            cb_type: CommandBufferType::NoPrefetch,
            words: None,
            entry_address: addr,
            entry_count: count,
            starts_submission: None,
        };
        feed.queue.push_back(make_noprefetch(VA_PAGE, 8));
        feed.queue.push_back(make_lazy(VA_PAGE + 32, 8, None));
        feed.queue.push_back(make_noprefetch(VA_PAGE + 64, 8));

        // NoPrefetch head does NOT absorb the following contiguous Prefetch entry.
        assert_eq!(
            feed.try_advance_sub0_step_same_page(false, 0, &cached_pages),
            Sub0AdvanceStep::AdvancedSamePage(way1 as u8)
        );
        assert_eq!(feed.current_words().1.len(), 8);
        assert_eq!(feed.queue.len(), 2);

        // Prefetch head does NOT absorb the following contiguous NoPrefetch entry.
        assert_eq!(
            feed.try_advance_sub0_step_same_page(false, 0, &cached_pages),
            Sub0AdvanceStep::AdvancedSamePage(way1 as u8)
        );
        assert_eq!(feed.current_words().1.len(), 8);
        assert_eq!(feed.queue.len(), 1);
        let _ = feed.queue.pop_front();

        // Coalesce 3 contiguous Prefetch entries [0..8, 8..16, 16..24], then
        // yield at word 3 (inside entry 0): tail holds ONLY entry 0's remaining
        // 5 words, while entries 1 & 2 are restored lazily (`words: None`) in FIFO order.
        feed.queue.push_back(make_lazy(VA_PAGE, 8, None));
        feed.queue.push_back(make_lazy(VA_PAGE + 32, 8, None));
        feed.queue.push_back(make_lazy(VA_PAGE + 64, 8, None));
        assert_eq!(
            feed.try_advance_sub0_step_same_page(false, 0, &cached_pages),
            Sub0AdvanceStep::AdvancedSamePage(way1 as u8)
        );
        assert_eq!(feed.current_words().1.len(), 24);
        assert!(feed.queue.is_empty());

        let mut on_sub = |_| {};
        let mut on_rel = || {};
        let mut try_clean = |_, _| true;
        assert!(
            feed.finish_and_next(Some(3), &mut on_sub, &mut on_rel, &mut try_clean)
                .is_none()
        );
        assert_eq!(feed.queue.len(), 2);
        assert_eq!(feed.queue[0].entry_address, VA_PAGE + 32);
        assert_eq!(feed.queue[0].entry_count, 8);
        assert!(feed.queue[0].words.is_none());
        assert_eq!(feed.queue[1].entry_address, VA_PAGE + 64);
        assert_eq!(feed.queue[1].entry_count, 8);
        assert!(feed.queue[1].words.is_none());
        match feed.into_outcome() {
            RunCbOutcome::Yielded { tail, .. } => {
                assert_eq!(tail.entry_address, VA_PAGE + 12);
                assert_eq!(tail.entry_count, 5);
                assert_eq!(tail.words.as_ref().unwrap().as_slice().len(), 5);
            }
            RunCbOutcome::Completed => panic!("expected Yielded outcome"),
        }
    }

    #[test]
    fn wave_21_81_peek_and_pop_split_words_5_respects_noprefetch_and_submission_boundaries() {
        use crate::memory::PteKind;
        use crate::memory::memory_manager::PhysicalMemoryOps;

        const PA_BASE: u64 = 0x2000;
        const VA_BASE: u64 = 0x8000_0000;
        const TOTAL_BYTES: usize = 0xA000;
        const TOTAL_WORDS: usize = TOTAL_BYTES / 4;

        #[repr(align(4096))]
        struct AlignedBacking([u32; TOTAL_WORDS]);

        struct TestSplitBackingMem(Arc<AlignedBacking>);

        impl PhysicalMemoryOps for TestSplitBackingMem {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let start = usize::try_from(pa).expect("pa fits");
                // SAFETY: `AlignedBacking` holds `TOTAL_BYTES` initialized `u32` bytes.
                let bytes = unsafe {
                    std::slice::from_raw_parts(self.0.0.as_ptr().cast::<u8>(), TOTAL_BYTES)
                };
                data.copy_from_slice(&bytes[start..start + data.len()]);
            }
            fn read_tracked(&self, pa: u64, data: &mut [u8]) {
                self.read(pa, data);
            }
            fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut v = vec![0u8; size];
                self.read(pa, &mut v);
                v
            }
            fn write(&self, _pa: u64, _data: &[u8]) {}
            fn write_tracked_resource(&self, _pa: u64, _data: &[u8]) {}
            fn write_untracked(&self, _pa: u64, _data: &[u8]) {}
            fn write_with_redundancy_check(&self, _pa: u64, _data: &[u8]) -> bool {
                true
            }
            fn is_mapped(&self, _pa: u64) -> bool {
                true
            }
            fn backing_host_info(&self) -> Option<(usize, usize)> {
                Some((self.0.0.as_ptr() as usize, TOTAL_BYTES))
            }
            fn translate_to_backing_pa(&self, pa: u64) -> Option<u64> {
                ((pa as usize) < TOTAL_BYTES).then_some(pa)
            }
        }

        struct DummyProc {
            mm: Arc<MemoryManager>,
        }
        impl FifoProcessor for DummyProc {
            fn memory_manager(&self) -> &MemoryManager {
                &self.mm
            }
            fn process(&self, _base_gpu_va: u64, _words: &[i32]) {}
            fn force_all_dirty(&self) {}
        }

        #[allow(clippy::large_stack_arrays)]
        let mut backing = Box::new(AlignedBacking([0u32; TOTAL_WORDS]));
        for (i, slot) in backing.0.iter_mut().enumerate() {
            *slot = (0x5000_0000_u32 + (i as u32)).to_le();
        }
        let backing_arc: Arc<AlignedBacking> = Arc::from(backing);
        let mm = Arc::new(MemoryManager::new(Box::new(TestSplitBackingMem(
            backing_arc,
        ))));
        mm.map(PA_BASE, VA_BASE, 0x8000, PteKind::Pitch);

        let proc: Arc<dyn FifoProcessor> = Arc::new(DummyProc { mm });
        let mut device = GPFifoDevice::new();
        device.ib_enable = true;

        let make_entry =
            |proc_id: u16,
             cb_type: CommandBufferType,
             addr: u64,
             count: u32,
             starts: Option<SubmissionSerial>| CommandBuffer {
                processor_id: proc_id,
                cb_type,
                words: None,
                entry_address: addr,
                entry_count: count,
                starts_submission: starts,
            };

        let mut queue = VecDeque::from([
            // 1. Valid 5-word lazy Prefetch entry inside page 0
            make_entry(0, CommandBufferType::Prefetch, VA_BASE + 0x10, 5, None),
            // 2. Valid 5-word lazy Prefetch entry crossing page 0 -> page 1 boundary (+0xFF8..+0x100C)
            make_entry(0, CommandBufferType::Prefetch, VA_BASE + 0xFF8, 5, None),
            // 3. NoPrefetch (Entry1Sync::Wait) 5-word entry IS accepted (single entry, no coalescing past it)
            make_entry(0, CommandBufferType::NoPrefetch, VA_BASE + 0x1020, 5, None),
            // 4. Valid 4-word DrawArraysIndirect entry
            make_entry(0, CommandBufferType::NoPrefetch, VA_BASE + 0x1038, 4, None),
            // 5. Valid 2-word AmpereDrawMeshTasksIndirect entry
            make_entry(0, CommandBufferType::Prefetch, VA_BASE + 0x1048, 2, None),
            // 6. `starts_submission.is_some()` 5-word entry MUST be rejected without popping!
            make_entry(
                0,
                CommandBufferType::Prefetch,
                VA_BASE + 0x1050,
                5,
                Some(SubmissionSerial::next()),
            ),
            // 7. Wrong processor_id MUST be rejected without popping!
            make_entry(1, CommandBufferType::Prefetch, VA_BASE + 0x1068, 5, None),
            // 8. entry_count != 5 MUST be rejected without popping!
            make_entry(0, CommandBufferType::Prefetch, VA_BASE + 0x1080, 6, None),
        ]);

        let mut scratch = Vec::new();
        let mut page_cache = LazyPageCache::new_boxed();
        let dummy_first = make_entry(0, CommandBufferType::Prefetch, VA_BASE, 0, None);
        let mut feed = BatchEntryFeed::new(
            &device,
            0,
            &proc,
            dummy_first,
            false,
            &mut queue,
            &[],
            &mut scratch,
            &mut page_cache,
        );
        feed.pending_first = None;
        feed.current = Some(make_entry(0, CommandBufferType::Prefetch, VA_BASE, 2, None));

        // 1. Same-page 5-word Prefetch entry pops cleanly with exact values.
        let (addr0, w0) = feed
            .peek_and_pop_split_words_5()
            .expect("valid same-page 5-word Prefetch entry must fuse");
        assert_eq!(addr0, VA_BASE + 0x10);
        let base_idx0 = ((PA_BASE + 0x10) / 4) as u32;
        assert_eq!(
            w0,
            [
                (0x5000_0000 + base_idx0) as i32,
                (0x5000_0000 + base_idx0 + 1) as i32,
                (0x5000_0000 + base_idx0 + 2) as i32,
                (0x5000_0000 + base_idx0 + 3) as i32,
                (0x5000_0000 + base_idx0 + 4) as i32,
            ]
        );
        assert_eq!(feed.current_words().1.len(), 0);
        assert_eq!(feed.entries_in_window, 1);
        assert_eq!(feed.words_in_window, 5);
        // Verify direct-mapped 64-entry `split_pages` slot was populated.
        let slot0 = ((VA_BASE >> 12) as usize) & 63;
        assert_eq!(feed.split_pages[slot0].0, VA_BASE);
        assert_ne!(feed.split_pages[slot0].2, 0);

        // 2. Cross-page 5-word Prefetch entry pops cleanly with exact values across page boundary.
        let (addr1, w1) = feed
            .peek_and_pop_split_words_5()
            .expect("valid cross-page 5-word Prefetch entry must fuse");
        assert_eq!(addr1, VA_BASE + 0xFF8);
        let base_idx1 = ((PA_BASE + 0xFF8) / 4) as u32;
        assert_eq!(
            w1,
            [
                (0x5000_0000 + base_idx1) as i32,
                (0x5000_0000 + base_idx1 + 1) as i32,
                (0x5000_0000 + base_idx1 + 2) as i32,
                (0x5000_0000 + base_idx1 + 3) as i32,
                (0x5000_0000 + base_idx1 + 4) as i32,
            ]
        );
        let slot1 = (((VA_BASE + 0x1000) >> 12) as usize) & 63;
        assert_eq!(feed.split_pages[slot1].0, VA_BASE + 0x1000);

        // 3. `NoPrefetch` 5-word entry IS fused cleanly and preserves `cb_type`.
        let (addr2, w2) = feed
            .peek_and_pop_split_words_5()
            .expect("valid 5-word NoPrefetch entry must fuse");
        assert_eq!(addr2, VA_BASE + 0x1020);
        let base_idx2 = ((PA_BASE + 0x1020) / 4) as u32;
        assert_eq!(w2[0], (0x5000_0000 + base_idx2) as i32);
        assert_eq!(
            feed.current.as_ref().expect("active current").cb_type,
            CommandBufferType::NoPrefetch
        );

        // 4. 4-word (`DrawArraysIndirect`) entry fuses via `peek_and_pop_split_words_small(4, ...)`.
        let mut small_out = [0i32; 5];
        let addr3 = feed
            .peek_and_pop_split_words_small(4, &mut small_out)
            .expect("valid 4-word entry must fuse");
        assert_eq!(addr3, VA_BASE + 0x1038);
        let base_idx3 = ((PA_BASE + 0x1038) / 4) as u32;
        assert_eq!(
            small_out[..4],
            [
                (0x5000_0000 + base_idx3) as i32,
                (0x5000_0000 + base_idx3 + 1) as i32,
                (0x5000_0000 + base_idx3 + 2) as i32,
                (0x5000_0000 + base_idx3 + 3) as i32,
            ]
        );

        // 5. 2-word (`AmpereDrawMeshTasksIndirect`) entry fuses via `peek_and_pop_split_words_small(2, ...)`.
        let mut mesh_out = [0i32; 5];
        let addr4 = feed
            .peek_and_pop_split_words_small(2, &mut mesh_out)
            .expect("valid 2-word entry must fuse");
        assert_eq!(addr4, VA_BASE + 0x1048);
        let base_idx4 = ((PA_BASE + 0x1048) / 4) as u32;
        assert_eq!(
            mesh_out[..2],
            [
                (0x5000_0000 + base_idx4) as i32,
                (0x5000_0000 + base_idx4 + 1) as i32,
            ]
        );

        // 6. `starts_submission` boundary MUST NOT be popped or fused.
        let len_before = feed.queue.len();
        assert!(feed.peek_and_pop_split_words_5().is_none());
        assert_eq!(feed.queue.len(), len_before);
        let _ = feed.queue.pop_front();

        // 7. Wrong processor_id MUST NOT be popped or fused.
        let len_before = feed.queue.len();
        assert!(feed.peek_and_pop_split_words_5().is_none());
        assert_eq!(feed.queue.len(), len_before);
        let _ = feed.queue.pop_front();

        // 8. `entry_count != 5` MUST NOT be popped or fused.
        let len_before = feed.queue.len();
        assert!(feed.peek_and_pop_split_words_5().is_none());
        assert_eq!(feed.queue.len(), len_before);
    }

    #[test]
    fn copy_words_from_backing_ptr_avx2_and_scalar_match_all_lengths_and_alignments() {
        let mut src = vec![0u32; 96];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = (0xA1B2_0000_u32 + (i as u32)).to_le();
        }
        let base_addr = src.as_ptr() as usize;
        for align_off in [0usize, 1] {
            for len in [
                0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 23, 24, 31, 32, 33, 47, 64,
            ] {
                let mut out_scalar = vec![0i32; len];
                let mut out_avx2 = vec![0i32; len];
                // SAFETY: `align_off + len <= 96` and `src` is 4-byte aligned.
                unsafe {
                    BatchEntryFeed::copy_words_from_backing_ptr(
                        base_addr + align_off * 4,
                        &mut out_scalar,
                        false,
                    );
                    BatchEntryFeed::copy_words_from_backing_ptr(
                        base_addr + align_off * 4,
                        &mut out_avx2,
                        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
                        has_avx2(),
                        #[cfg(not(all(target_arch = "x86_64", target_endian = "little")))]
                        false,
                    );
                }
                let expected: Vec<i32> = (0..len)
                    .map(|i| (0xA1B2_0000_u32 + ((align_off + i) as u32)) as i32)
                    .collect();
                assert_eq!(out_scalar, expected, "scalar align={align_off} len={len}");
                assert_eq!(out_avx2, expected, "avx2 align={align_off} len={len}");
            }
        }
    }
}
