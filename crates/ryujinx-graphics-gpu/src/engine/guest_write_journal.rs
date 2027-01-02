// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Journal of the guest memory writes made by the engines themselves.
//!
//! Shaders that dereference raw GPU pointers can read any buffer, so before one
//! runs all buffers within its reach are searched for guest writes that still
//! have to be uploaded. That search visits thousands of buffers, and was repeated
//! whenever the sequence number changed. Engines advance that number for each of
//! their own writes though (e.g. for the constants uploaded ahead of every single
//! dispatch), while what the search is after are writes by the guest CPU.
//!
//! The GPU is only guaranteed to see CPU writes made before it was handed the
//! commands, or before it waited for the CPU. If neither happened since the last
//! search, and all other writes were recorded here, then the recorded ranges are
//! all that is left to look at.
//!
//! Being handed commands is a matter of when the guest submitted them, not of when
//! they are executed. Whenever the GPU lags behind, there are submissions waiting
//! that are older than the last search, which thus saw all writes they rely on.
//!
//! Likewise, waiting for a syncpoint is only waiting for the CPU if that is who
//! incremented it. Usually it was another channel, to have one start when the other is
//! done. Whatever the CPU wrote ahead of that was either written before the commands
//! of that channel were submitted, or is something that channel waited for itself. The
//! same goes for semaphores in memory, as long as they hold what a channel released.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use ryujinx_graphics_gal::Renderer;
use ryujinx_memory::range::AddressRange;

use crate::gpu_context::{GpuContext, SequencePoint};
use crate::memory::counter_cache::VaHasher;
use crate::memory::{Buffer, BufferCache, MemoryManager, PAGE_MASK, PTE_UNMAPPED};
use crate::synchronization::{IncrementRun, SynchronizationManager, SyncpointOrigin};

/// Recorded writes above which searching all buffers is the better choice.
const MAX_RECORDED_WRITES: usize = 16384;

/// Released semaphores to remember. Raised to 4096 to absorb large multi-channel
/// semaphore/payload rings without triggering periodic map clears.
const MAX_RELEASED_SEMAPHORES: usize = 4096;

/// Direct-mapped lock-free hot cache of recently released semaphores already
/// registered in `State::gpu_semaphores`.
const HOT_SEMAPHORE_SLOTS: usize = 4096;

#[inline]
const fn hot_semaphore_slot(pa: u64) -> usize {
    const { assert!(HOT_SEMAPHORE_SLOTS == 4096) };
    (((pa >> 2).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 52) as usize
}

/// One direct-mapped lock-free seqlock slot for a hot released semaphore.
struct HotSemaphoreSlot {
    /// Even = quiescent, odd = writer holds exclusive update right.
    seq: AtomicU64,
    /// `GuestWriteJournal::hot_epoch` at which this slot was populated
    /// (`0` or mismatch with `hot_epoch` = empty).
    epoch: AtomicU64,
    /// Physical address of the cached semaphore (`PTE_UNMAPPED` = empty).
    pa: AtomicU64,
    /// Latest payload written by a channel sharing this journal.
    payload: AtomicU64,
    /// [`ReleasedSemaphore::is_acquired`] for that payload.
    is_acquired: AtomicBool,
    /// `writes_epoch` at which `(pa, recorded_size)` was recorded in `State::writes`.
    recorded_epoch: AtomicU64,
    /// Maximum byte size recorded for `pa` at `recorded_epoch`.
    recorded_size: AtomicU64,
}

impl HotSemaphoreSlot {
    const fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
            pa: AtomicU64::new(PTE_UNMAPPED),
            payload: AtomicU64::new(0),
            is_acquired: AtomicBool::new(false),
            recorded_epoch: AtomicU64::new(u64::MAX),
            recorded_size: AtomicU64::new(0),
        }
    }

    #[inline]
    fn lock_write(&self) -> u64 {
        loop {
            let s = self.seq.load(Ordering::Acquire);
            if (s & 1) == 0
                && self
                    .seq
                    .compare_exchange_weak(s, s + 1, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                return s;
            }
            std::hint::spin_loop();
        }
    }
}

/// What is known about a semaphore that a channel released.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReleasedSemaphore {
    /// What it was last released with.
    payload: u64,
    /// Whether someone waited for exactly that payload since.
    is_acquired: bool,
}

impl ReleasedSemaphore {
    /// Returns a semaphore that was just released with `payload`.
    const fn new(payload: u64) -> Self {
        Self {
            payload,
            is_acquired: false,
        }
    }
}

/// Journals by the buffer cache they belong to.
type JournalRegistry = Vec<(Weak<Mutex<BufferCache>>, Weak<GuestWriteJournal>)>;

/// Searches that became necessary, by [`InvalidationCause`].
static INVALIDATIONS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Why all buffers have to be searched again.
#[derive(Clone, Copy, Debug)]
enum InvalidationCause {
    /// The guest submitted commands after the last search.
    Submission,
    /// A semaphore was acquired that no channel is known to have released.
    Semaphore,
    /// Someone else than the channels incremented a syncpoint that was waited for.
    Syncpoint,
    /// Something that was not, or could not be, recorded.
    Other,
}

/// How often a search was not good enough anymore, for `RYUJINX_DIAG_STATS=1`: because of
/// a submission, a semaphore, a syncpoint, or anything else.
#[must_use]
pub fn invalidation_counts() -> [u64; 4] {
    INVALIDATIONS
        .each_ref()
        .map(|count| count.load(Ordering::Relaxed))
}

/// Serial number of the last submission.
static LAST_SUBMISSION: AtomicU64 = AtomicU64::new(0);

/// Tells in which order the guest submitted commands, across all channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct SubmissionSerial(u64);

impl SubmissionSerial {
    /// Returns the serial of a new submission.
    ///
    /// Has to be called while the guest is still submitting, as opposed to when the
    /// commands are executed: whoever finds this to be the latest one also sees all
    /// that the guest wrote ahead of the submission.
    #[must_use]
    pub fn next() -> Self {
        Self(LAST_SUBMISSION.fetch_add(1, Ordering::Release) + 1)
    }

    /// Returns the serial of the last submission so far.
    fn latest() -> Self {
        Self(LAST_SUBMISSION.load(Ordering::Acquire))
    }
}

/// State since the last search of all buffers.
#[derive(Default)]
struct State {
    /// Sequence number of the last search, unless all buffers have to be searched
    /// again because something happened that was not recorded.
    searched: Option<i32>,
    /// [`SequencePoint::writes`] that differs from that of the last search only by
    /// recorded writes.
    covered: u32,
    /// Sequence number last handed out for a search. The buffer cache does not
    /// search twice for the same one.
    last_requested: Option<i32>,
    /// The last submission as of the last search.
    submission: SubmissionSerial,
    /// Physical address and size of the recorded writes.
    writes: Vec<(u64, u64)>,
    /// Who incremented a syncpoint, by its ID, as of the last wait for it.
    awaited: HashMap<u32, IncrementRun>,
    /// Last release of each semaphore by a channel, by the physical address of the
    /// semaphore.
    ///
    /// Outlives the searches: whatever the channel had to see before the release, it had
    /// all buffers searched for by itself.
    gpu_semaphores: HashMap<u64, ReleasedSemaphore, BuildHasherDefault<VaHasher>>,
}

impl State {
    /// Forgets all recorded writes, so that all buffers are searched next time.
    fn invalidate(&mut self, cause: InvalidationCause) {
        if self.searched.take().is_some() {
            INVALIDATIONS[cause as usize].fetch_add(1, Ordering::Relaxed);
        }
        self.writes.clear();
    }
}

/// Merges two writes `(address, size)` that overlap, adjoin or share a page.
///
/// Guest writes are tracked by page, so the bytes in between two writes to the
/// same one make no difference. Pages that neither wrote to are never included.
fn merge_writes(a: (u64, u64), b: (u64, u64)) -> Option<(u64, u64)> {
    let (a_end, b_end) = (a.0.saturating_add(a.1), b.0.saturating_add(b.1));
    let adjoin = a.0 <= b_end && b.0 <= a_end;
    let share_page = a.0 & !PAGE_MASK < b_end && b.0 & !PAGE_MASK < a_end;
    (adjoin || share_page).then(|| {
        let start = a.0.min(b.0);
        (start, a_end.max(b_end) - start)
    })
}

/// Sorts `writes` by physical address and coalesces overlapping, adjoining, or
/// same-page `(address, size)` entries in place.
fn coalesce_writes(writes: &mut Vec<(u64, u64)>) {
    if writes.len() < 2 {
        return;
    }
    writes.sort_unstable();
    let mut dst = 0usize;
    for src in 1..writes.len() {
        let next = writes[src];
        if let Some(merged) = merge_writes(writes[dst], next) {
            writes[dst] = merged;
        } else {
            dst += 1;
            writes[dst] = next;
        }
    }
    writes.truncate(dst + 1);
}

/// Whether the semaphore at `gpu_va`, which has to be mapped, holds `payload` right now.
fn holds_payload(memory: &MemoryManager, gpu_va: u64, payload: u64) -> bool {
    // SAFETY: Any bit pattern is a valid integer.
    unsafe {
        // Only semaphores with 64 bits have anything in the upper half.
        if payload > u64::from(u32::MAX) {
            memory.read_val::<u64>(gpu_va, false) == payload
        } else {
            memory.read_val::<u32>(gpu_va, false) == payload as u32
        }
    }
}

/// Records guest memory writes made by the engines of all channels that share a
/// [`BufferCache`].
///
/// An engine that writes guest memory has to either record the write or call
/// [`Self::invalidate`]. Advancing the sequence number without going through
/// [`Self::advance_sequence`] has the same effect as the latter.
pub struct GuestWriteJournal {
    /// Lock-free mirror of `state.searched.is_some()`: without a prior search,
    /// there is no point in recording anything.
    recording: AtomicBool,
    /// Lock-free mirror of `!state.writes.is_empty()`, as far as `recording` is set.
    has_pending_writes: AtomicBool,
    /// Lock-free mirror of `state.covered` (upper half) and the number in `state.searched`
    /// (lower half), as far as `recording` is set.
    covered_search: AtomicU64,
    /// Highest [`SubmissionSerial`] begun across channels sharing this journal
    /// (monotonic, used to advance the GPU sequence once per new CPU submission).
    last_begun_submission: AtomicU64,
    /// Monotonic epoch incremented whenever `state.writes` is drained or
    /// cleared, allowing hot semaphore releases already recorded in the current
    /// epoch to update their payload lock-free without acquiring `self.state`.
    writes_epoch: AtomicU64,
    /// Monotonic epoch bumped in `O(1)` by [`Self::clear_all_hot_semaphores`]
    /// to invalidate every [`HotSemaphoreSlot`] without an `O(N)` clear loop.
    hot_epoch: AtomicU64,
    /// Direct-mapped lock-free seqlock cache of recently released semaphores
    /// already present in `state.gpu_semaphores`.
    hot_semaphores: Box<[HotSemaphoreSlot]>,
    state: Mutex<State>,
    /// Stands for the channels that share this journal.
    origin: SyncpointOrigin,
}

impl Default for GuestWriteJournal {
    fn default() -> Self {
        Self {
            recording: AtomicBool::default(),
            has_pending_writes: AtomicBool::default(),
            covered_search: AtomicU64::default(),
            last_begun_submission: AtomicU64::default(),
            writes_epoch: AtomicU64::new(1),
            hot_epoch: AtomicU64::new(1),
            hot_semaphores: (0..HOT_SEMAPHORE_SLOTS)
                .map(|_| HotSemaphoreSlot::empty())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            state: Mutex::default(),
            origin: SyncpointOrigin::unique(),
        }
    }
}

impl GuestWriteJournal {
    /// Returns the journal shared by all users of `buffer_cache`.
    #[must_use]
    pub fn for_buffer_cache(buffer_cache: &Arc<Mutex<BufferCache>>) -> Arc<Self> {
        static JOURNALS: Mutex<JournalRegistry> = Mutex::new(Vec::new());

        let mut journals = JOURNALS.lock();
        journals
            .retain(|(cache, journal)| cache.strong_count() != 0 && journal.strong_count() != 0);
        let existing = journals
            .iter()
            .find(|(cache, _)| std::ptr::eq(cache.as_ptr(), Arc::as_ptr(buffer_cache)))
            .and_then(|(_, journal)| journal.upgrade());
        existing.unwrap_or_else(|| {
            let journal = Arc::new(Self::default());
            journals.push((Arc::downgrade(buffer_cache), Arc::downgrade(&journal)));
            journal
        })
    }

    /// Has all buffers searched next time, because the guest CPU may have written
    /// something that the GPU has to see, or an engine wrote something that was
    /// not recorded.
    #[inline]
    pub fn invalidate(&self) {
        self.invalidate_for(InvalidationCause::Other);
    }

    #[inline]
    fn invalidate_locked(&self, state: &mut State, cause: InvalidationCause) {
        state.invalidate(cause);
        self.writes_epoch.fetch_add(1, Ordering::AcqRel);
        self.recording.store(false, Ordering::Release);
    }

    #[inline]
    fn invalidate_for(&self, cause: InvalidationCause) {
        if self.recording.load(Ordering::Relaxed) {
            let mut state = self.state.lock();
            self.invalidate_locked(&mut state, cause);
        }
    }

    /// Notes that the commands executed from now on belong to `submission`.
    ///
    /// They may rely on anything the guest CPU wrote before it submitted them. The
    /// last search is only good enough if that happened before it.
    #[inline]
    pub fn begin_submission(&self, submission: SubmissionSerial) {
        if self.recording.load(Ordering::Relaxed) {
            let mut state = self.state.lock();
            if state.submission < submission {
                self.invalidate_locked(&mut state, InvalidationCause::Submission);
            }
        }
    }

    /// Records that `submission` has started executing, returning `true` only
    /// when it strictly advances past the highest submission previously begun
    /// on this journal.
    #[inline]
    pub fn note_submission_begun(&self, submission: SubmissionSerial) -> bool {
        self.last_begun_submission
            .fetch_max(submission.0, Ordering::AcqRel)
            < submission.0
    }

    /// Increments a syncpoint on behalf of a channel that shares this journal, so that
    /// [`Self::note_syncpoint_wait`] can tell this from one by the guest CPU.
    pub fn increment_syncpoint(&self, synchronization: &SynchronizationManager, id: u32) {
        synchronization.increment_syncpoint_by(id, self.origin);
    }

    /// Notes that a channel waited for the syncpoint `id` to be reached, which has
    /// happened by now.
    ///
    /// If only channels that share this journal incremented it since the last such wait,
    /// the CPU was not involved. They had all buffers searched again themselves for what
    /// it wrote before they got to see their commands, or before anything they waited
    /// for, and have recorded what they wrote. Anyone else may have written more.
    ///
    /// Returns `true` when the syncpoint could have been signaled by the guest CPU or
    /// another device/journal (invalidating the journal), or `false` when it was
    /// already known to be incremented solely by channels sharing this journal.
    pub fn note_syncpoint_wait(&self, synchronization: &SynchronizationManager, id: u32) -> bool {
        let run = synchronization.last_increment_run(id);
        let mut state = self.state.lock();
        let is_known = state.awaited.insert(id, run) == Some(run);
        if !is_known || run.origin() != self.origin {
            self.invalidate_locked(&mut state, InvalidationCause::Syncpoint);
            return true;
        }
        false
    }

    /// Reads the cached release of `pa` from `hot_semaphores` lock-free.
    #[inline]
    fn read_hot_semaphore(&self, pa: u64) -> Option<ReleasedSemaphore> {
        let cur_epoch = self.hot_epoch.load(Ordering::Acquire);
        let slot = &self.hot_semaphores[hot_semaphore_slot(pa)];
        loop {
            let s0 = slot.seq.load(Ordering::Acquire);
            if (s0 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let slot_epoch = slot.epoch.load(Ordering::Relaxed);
            let cur_pa = slot.pa.load(Ordering::Relaxed);
            let released = ReleasedSemaphore {
                payload: slot.payload.load(Ordering::Relaxed),
                is_acquired: slot.is_acquired.load(Ordering::Relaxed),
            };
            std::sync::atomic::fence(Ordering::Acquire);
            if slot.seq.load(Ordering::Relaxed) == s0 {
                return (slot_epoch == cur_epoch
                    && cur_pa == pa
                    && self.hot_epoch.load(Ordering::Acquire) == cur_epoch)
                    .then_some(released);
            }
        }
    }

    /// Notes that someone waited for `payload`, which the semaphore at `pa` was released
    /// with. Does nothing if it was released with something else since.
    fn mark_semaphore_acquired(&self, pa: u64, payload: u64) {
        let slot = &self.hot_semaphores[hot_semaphore_slot(pa)];
        let s = slot.lock_write();
        let is_hot = slot.epoch.load(Ordering::Relaxed) == self.hot_epoch.load(Ordering::Acquire)
            && slot.pa.load(Ordering::Relaxed) == pa;
        if is_hot && slot.payload.load(Ordering::Relaxed) == payload {
            slot.is_acquired.store(true, Ordering::Relaxed);
        }
        slot.seq.store(s + 2, Ordering::Release);
        if is_hot {
            return;
        }
        if let Some(entry) = self.state.lock().gpu_semaphores.get_mut(&pa) {
            entry.is_acquired |= entry.payload == payload;
        }
    }

    /// Clears all entries in `hot_semaphores` in `O(1)` via a `hot_epoch` bump
    /// (called under `self.state.lock()` when `state.gpu_semaphores` clears at
    /// `MAX_RELEASED_SEMAPHORES`).
    #[inline]
    fn clear_all_hot_semaphores(&self) {
        self.hot_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Removes `pa` from `hot_semaphores` if present (called under `self.state.lock()`).
    #[inline]
    fn remove_hot_semaphore_locked(&self, pa: u64) {
        let cur_epoch = self.hot_epoch.load(Ordering::Relaxed);
        let slot = &self.hot_semaphores[hot_semaphore_slot(pa)];
        if slot.epoch.load(Ordering::Relaxed) == cur_epoch && slot.pa.load(Ordering::Relaxed) == pa
        {
            let s = slot.lock_write();
            if slot.epoch.load(Ordering::Relaxed) == cur_epoch
                && slot.pa.load(Ordering::Relaxed) == pa
            {
                slot.epoch.store(0, Ordering::Relaxed);
                slot.pa.store(PTE_UNMAPPED, Ordering::Relaxed);
            }
            slot.seq.store(s + 2, Ordering::Release);
        }
    }

    /// Installs `(pa, payload, recorded_epoch, size)` into `hot_semaphores`,
    /// flushing any evicted hot semaphore's newer fast-path state back into
    /// `state.gpu_semaphores` first (caller holds `self.state.lock()`).
    #[inline]
    fn install_hot_semaphore_locked(
        &self,
        state: &mut State,
        pa: u64,
        payload: u64,
        recorded_epoch: u64,
        size: u64,
    ) {
        let cur_epoch = self.hot_epoch.load(Ordering::Relaxed);
        let slot = &self.hot_semaphores[hot_semaphore_slot(pa)];
        let s = slot.lock_write();
        let old_live = slot.epoch.load(Ordering::Relaxed) == cur_epoch;
        let old_pa = if old_live {
            slot.pa.load(Ordering::Relaxed)
        } else {
            PTE_UNMAPPED
        };
        if old_pa != PTE_UNMAPPED && old_pa != pa {
            if let Some(entry) = state.gpu_semaphores.get_mut(&old_pa) {
                *entry = ReleasedSemaphore {
                    payload: slot.payload.load(Ordering::Relaxed),
                    is_acquired: slot.is_acquired.load(Ordering::Relaxed),
                };
            }
        }
        slot.epoch.store(cur_epoch, Ordering::Relaxed);
        slot.pa.store(pa, Ordering::Relaxed);
        slot.payload.store(payload, Ordering::Relaxed);
        slot.is_acquired.store(false, Ordering::Relaxed);
        if old_live
            && old_pa == pa
            && recorded_epoch != u64::MAX
            && slot.recorded_epoch.load(Ordering::Relaxed) == recorded_epoch
        {
            let prev_sz = slot.recorded_size.load(Ordering::Relaxed);
            if size > prev_sz {
                slot.recorded_size.store(size, Ordering::Relaxed);
            }
        } else {
            slot.recorded_epoch.store(recorded_epoch, Ordering::Relaxed);
            slot.recorded_size.store(size, Ordering::Relaxed);
        }
        slot.seq.store(s + 2, Ordering::Release);
    }

    /// Records a single-page semaphore release at pre-translated physical
    /// address `pa`, avoiding redundant GPU page-table translations, mutex
    /// acquisitions, and `HashMap` churn on repeated semaphore releases.
    #[inline]
    pub fn record_semaphore_release_pa(&self, pa: u64, size: u64, payload: u64) {
        if pa == PTE_UNMAPPED {
            return;
        }
        // Lock-free fast path for hot semaphore PAs already registered in
        // `state.gpu_semaphores` when either the journal is not recording or
        // `(pa, size)` was already recorded in the current `writes_epoch`.
        let cur_epoch = self.hot_epoch.load(Ordering::Acquire);
        let slot = &self.hot_semaphores[hot_semaphore_slot(pa)];
        let s0 = slot.seq.load(Ordering::Acquire);
        if (s0 & 1) == 0
            && slot.epoch.load(Ordering::Relaxed) == cur_epoch
            && slot.pa.load(Ordering::Relaxed) == pa
        {
            let rec = self.recording.load(Ordering::Acquire);
            let epoch_ok = !rec
                || size == 0
                || (slot.recorded_epoch.load(Ordering::Relaxed)
                    == self.writes_epoch.load(Ordering::Acquire)
                    && slot.recorded_size.load(Ordering::Relaxed) >= size);
            if epoch_ok {
                if slot.payload.load(Ordering::Relaxed) == payload
                    && !slot.is_acquired.load(Ordering::Relaxed)
                {
                    std::sync::atomic::fence(Ordering::Acquire);
                    if slot.seq.load(Ordering::Relaxed) == s0
                        && self.hot_epoch.load(Ordering::Acquire) == cur_epoch
                    {
                        return;
                    }
                } else if slot
                    .seq
                    .compare_exchange(s0, s0 + 1, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    let still_ok = slot.epoch.load(Ordering::Relaxed) == cur_epoch
                        && self.hot_epoch.load(Ordering::Acquire) == cur_epoch
                        && (!self.recording.load(Ordering::Acquire)
                            || size == 0
                            || (slot.recorded_epoch.load(Ordering::Relaxed)
                                == self.writes_epoch.load(Ordering::Acquire)
                                && slot.recorded_size.load(Ordering::Relaxed) >= size));
                    if still_ok {
                        slot.payload.store(payload, Ordering::Relaxed);
                        slot.is_acquired.store(false, Ordering::Relaxed);
                        slot.seq.store(s0 + 2, Ordering::Release);
                        if self.hot_epoch.load(Ordering::Acquire) == cur_epoch {
                            return;
                        }
                    } else {
                        slot.seq.store(s0 + 2, Ordering::Release);
                    }
                }
            }
        }

        let mut state = self.state.lock();
        let mut recorded_epoch = u64::MAX;
        if size != 0 && self.recording.load(Ordering::Relaxed) && state.searched.is_some() {
            self.has_pending_writes.store(true, Ordering::Release);
            if self.record_one_locked(&mut state, (pa, size)) {
                recorded_epoch = self.writes_epoch.load(Ordering::Acquire);
            }
        }
        let locked_epoch = self.hot_epoch.load(Ordering::Relaxed);
        if slot.epoch.load(Ordering::Relaxed) == locked_epoch
            && slot.pa.load(Ordering::Relaxed) == pa
        {
            // `pa` is already registered in `state.gpu_semaphores` and occupies
            // `slot`; skip HashMap probe/insert and only update the seqlock slot
            // when payload or recorded epoch/size actually changed, or the last
            // release was acquired.
            let payload_same = slot.payload.load(Ordering::Relaxed) == payload
                && !slot.is_acquired.load(Ordering::Relaxed);
            let epoch_same = recorded_epoch == u64::MAX
                || (slot.recorded_epoch.load(Ordering::Relaxed) == recorded_epoch
                    && slot.recorded_size.load(Ordering::Relaxed) >= size);
            if !(payload_same && epoch_same) {
                if !payload_same {
                    let released = ReleasedSemaphore::new(payload);
                    state.gpu_semaphores.insert(pa, released);
                }
                let s = slot.lock_write();
                slot.payload.store(payload, Ordering::Relaxed);
                slot.is_acquired.store(false, Ordering::Relaxed);
                if recorded_epoch != u64::MAX {
                    if slot.recorded_epoch.load(Ordering::Relaxed) == recorded_epoch {
                        if size > slot.recorded_size.load(Ordering::Relaxed) {
                            slot.recorded_size.store(size, Ordering::Relaxed);
                        }
                    } else {
                        slot.recorded_epoch.store(recorded_epoch, Ordering::Relaxed);
                        slot.recorded_size.store(size, Ordering::Relaxed);
                    }
                }
                slot.seq.store(s + 2, Ordering::Release);
            }
        } else {
            let semaphores = &mut state.gpu_semaphores;
            if semaphores.len() >= MAX_RELEASED_SEMAPHORES && !semaphores.contains_key(&pa) {
                // Acquiring any of those just has all buffers searched again.
                semaphores.clear();
                self.clear_all_hot_semaphores();
            }
            semaphores.insert(pa, ReleasedSemaphore::new(payload));
            self.install_hot_semaphore_locked(&mut state, pa, payload, recorded_epoch, size);
        }
    }

    /// Records that a channel which shares this journal released the semaphore at `gpu_va`
    /// with `payload`, by writing `size` bytes there.
    ///
    /// `payload` has to be what was written, as opposed to what is there by now: the CPU
    /// may have written something else already. See [`Self::note_semaphore_acquire`].
    ///
    /// Whoever acquires it may do so after another search, so this is remembered even if
    /// all buffers are going to be searched in any case.
    pub fn record_semaphore_release(
        &self,
        memory: &MemoryManager,
        gpu_va: u64,
        size: u64,
        payload: u64,
    ) {
        if size == 0 || (gpu_va ^ gpu_va.wrapping_add(size - 1)) < 0x1000 {
            let pa = memory.translate(gpu_va);
            self.record_semaphore_release_pa(pa, size, payload);
            return;
        }
        self.record_gpu_va(memory, gpu_va, size);
        let address = memory.translate(gpu_va);
        if address == PTE_UNMAPPED {
            return;
        }
        let mut state = self.state.lock();
        let semaphores = &mut state.gpu_semaphores;
        if semaphores.len() >= MAX_RELEASED_SEMAPHORES && !semaphores.contains_key(&address) {
            // Acquiring any of those just has all buffers searched again.
            semaphores.clear();
            self.clear_all_hot_semaphores();
        }
        semaphores.insert(address, ReleasedSemaphore::new(payload));
        self.install_hot_semaphore_locked(&mut state, address, payload, u64::MAX, 0);
    }

    /// Notes that a channel acquired the semaphore at `gpu_va`, for which it had to reach
    /// `expected` (the lower half, if it has 64 bits).
    ///
    /// If it still holds what a channel that shares this journal released it with, that
    /// is who was waited for, rather than the CPU. As in [`Self::note_syncpoint_wait`],
    /// there is nothing that this channel has to see and the other one did not then.
    ///
    /// That holds once per release for the exact payload. The semaphore may not be a
    /// counter but go back and forth between two values, in which case the CPU can signal
    /// it with what the channel did before. Nothing but the first acquire tells them apart,
    /// so any further one has all buffers searched, even if it is that of another channel.
    /// Those that wait for less are late, which only happens with counters.
    ///
    /// Returns `true` when the semaphore was not satisfied by a known channel release
    /// (i.e. a CPU->GPU sync that must advance the context sequence number).
    pub fn note_semaphore_acquire(
        &self,
        memory: &MemoryManager,
        gpu_va: u64,
        expected: u32,
    ) -> bool {
        let address = memory.translate(gpu_va);
        let released = if address == PTE_UNMAPPED {
            None
        } else {
            self.read_hot_semaphore(address)
                .or_else(|| self.state.lock().gpu_semaphores.get(&address).copied())
        };
        let is_exact = |released: &ReleasedSemaphore| released.payload as u32 == expected;
        let released = released.filter(|released| {
            let payload = released.payload;
            let is_reached = i32::try_from((payload as u32).wrapping_sub(expected)).is_ok();
            let is_used_up = released.is_acquired && is_exact(released);
            is_reached && !is_used_up && holds_payload(memory, gpu_va, payload)
        });
        let Some(released) = released else {
            // The CPU may write what the channel did later on, which is not to be mistaken
            // for that.
            if address != PTE_UNMAPPED {
                let mut state = self.state.lock();
                state.gpu_semaphores.remove(&address);
                self.remove_hot_semaphore_locked(address);
            }
            self.invalidate_for(InvalidationCause::Semaphore);
            return true;
        };
        if is_exact(&released) {
            self.mark_semaphore_acquired(address, released.payload);
        }
        false
    }

    /// Returns `true` when the journal is actively recording writes since the
    /// last full buffer search (lock-free fast check).
    #[inline]
    #[must_use]
    pub fn is_recording(&self) -> bool {
        self.recording.load(Ordering::Relaxed)
    }

    /// Records a write to physical memory.
    #[inline]
    pub fn record(&self, address: u64, size: u64) {
        if size == 0 || !self.recording.load(Ordering::Acquire) {
            return;
        }
        // Lock-free skip when `(address, size)` was already recorded in
        // `state.writes` for the current `writes_epoch`.
        let cur_epoch = self.hot_epoch.load(Ordering::Acquire);
        let slot = &self.hot_semaphores[hot_semaphore_slot(address)];
        let s0 = slot.seq.load(Ordering::Acquire);
        if (s0 & 1) == 0
            && slot.epoch.load(Ordering::Relaxed) == cur_epoch
            && slot.pa.load(Ordering::Relaxed) == address
            && slot.recorded_epoch.load(Ordering::Relaxed)
                == self.writes_epoch.load(Ordering::Acquire)
            && slot.recorded_size.load(Ordering::Relaxed) >= size
        {
            std::sync::atomic::fence(Ordering::Acquire);
            if slot.seq.load(Ordering::Relaxed) == s0
                && self.hot_epoch.load(Ordering::Acquire) == cur_epoch
            {
                return;
            }
        }
        self.record_all(&[(address, size)]);
    }

    /// Records a batch of physical memory `(address, size)` writes under a
    /// single lock acquisition, skipping zero-sized and `PTE_UNMAPPED` entries.
    #[inline]
    pub fn record_physical_batch(&self, ranges: &[(u64, u64)]) {
        if ranges.is_empty() || !self.recording.load(Ordering::Relaxed) {
            return;
        }
        let mut state = self.state.lock();
        if state.searched.is_none() {
            return;
        }
        let mut recorded = false;
        for &(address, size) in ranges {
            if size == 0 || address == PTE_UNMAPPED {
                continue;
            }
            if !recorded {
                self.has_pending_writes.store(true, Ordering::Release);
                recorded = true;
            }
            if !self.record_one_locked(&mut state, (address, size)) {
                return;
            }
        }
    }

    /// Records a write to GPU virtual memory.
    #[inline]
    pub fn record_gpu_va(&self, memory: &MemoryManager, gpu_va: u64, size: u64) {
        if size == 0 || !self.recording.load(Ordering::Relaxed) {
            return;
        }
        // Writes within a page are by far the most common.
        if (gpu_va ^ gpu_va.wrapping_add(size - 1)) < 0x1000 {
            let address = memory.translate(gpu_va);
            if address != PTE_UNMAPPED {
                self.record_all(&[(address, size)]);
            }
            return;
        }
        let range = memory.get_physical_regions(gpu_va, size);
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() != PTE_UNMAPPED {
                self.record_all(&[(sub.address(), sub.size())]);
            }
        }
    }

    fn record_one_locked(&self, state: &mut State, write: (u64, u64)) -> bool {
        // Most writes continue the previous one, or go to the same page.
        if let Some(last) = state.writes.last_mut() {
            if let Some(merged) = merge_writes(*last, write) {
                *last = merged;
                return true;
            }
        }
        if state.writes.len() >= MAX_RECORDED_WRITES {
            coalesce_writes(&mut state.writes);
            if let Some(last) = state.writes.last_mut() {
                if let Some(merged) = merge_writes(*last, write) {
                    *last = merged;
                    return true;
                }
            }
            if state.writes.len() >= MAX_RECORDED_WRITES {
                self.invalidate_locked(state, InvalidationCause::Other);
                return false;
            }
        }
        state.writes.push(write);
        true
    }

    fn record_all(&self, writes: &[(u64, u64)]) {
        let mut state = self.state.lock();
        if state.searched.is_none() {
            return;
        }
        self.has_pending_writes.store(true, Ordering::Release);
        for &write in writes {
            if !self.record_one_locked(&mut state, write) {
                return;
            }
        }
    }

    /// Advances the sequence number of `context` after a write that was recorded.
    pub fn advance_sequence<R: Renderer>(&self, context: &GpuContext<R>) {
        let before = context.sequence_point();
        context.advance_sequence();
        if self.recording.load(Ordering::Relaxed) {
            self.cover(before, context.sequence_point());
        }
    }

    /// Notes that `after` differs from `before` only by recorded writes, provided
    /// that it directly follows it, other than for new frames.
    fn cover(&self, before: SequencePoint, after: SequencePoint) {
        let mut state = self.state.lock();
        if state.covered == before.writes && after.writes == before.writes.wrapping_add(1) {
            state.covered = after.writes;
            self.publish_search(&state);
        } else {
            self.invalidate_locked(&mut state, InvalidationCause::Other);
        }
    }

    /// Updates `covered_search` after `state` changed.
    fn publish_search(&self, state: &State) {
        if let Some(searched) = state.searched {
            let search = (u64::from(state.covered) << 32) | u64::from(searched as u32);
            self.covered_search.store(search, Ordering::Release);
        }
    }

    /// Sequence number of the last search if nothing was written up to `current` since, so
    /// that there is nothing to upload. Does not lock the state, as that is the case for most
    /// of the dispatches that directly follow each other.
    fn search_without_writes(&self, current: SequencePoint) -> Option<i32> {
        // Ahead of the flags: a write is recorded before it is covered.
        let search = self.covered_search.load(Ordering::Acquire);
        let is_sufficient = (search >> 32) as u32 == current.writes
            && self.recording.load(Ordering::Acquire)
            && !self.has_pending_writes.load(Ordering::Acquire);
        is_sufficient.then_some(search as u32 as i32)
    }

    /// Prepares for a shader that can read any BDA-exposed buffer. Has to be
    /// called ahead of every
    /// [`sync_bda_page_table`](crate::memory::support_buffer_updater::SupportBufferUpdater::sync_bda_page_table),
    /// which has to be passed the returned sequence number instead of
    /// that of the `context`.
    ///
    /// Uploads the recorded writes if that is sufficient. In that case, the
    /// returned sequence number is that of the last search, which keeps the buffer
    /// cache from searching again.
    pub fn prepare_bda_sync<R: Renderer>(
        &self,
        context: &GpuContext<R>,
        buffer_cache: &BufferCache,
    ) -> i32 {
        let current = context.sequence_point();
        if let Some(searched) = self.search_without_writes(current) {
            return searched;
        }
        let (searched, mut writes) = {
            let mut state = self.state.lock();
            // Advance `writes_epoch` before clearing `has_pending_writes` so no
            // lock-free reader can observe the stale epoch after pending writes
            // have been drained or invalidated.
            self.writes_epoch.fetch_add(1, Ordering::AcqRel);
            // Either way, none are left.
            self.has_pending_writes.store(false, Ordering::Release);
            match state.searched {
                Some(searched) if state.covered == current.writes => {
                    (searched, std::mem::take(&mut state.writes))
                }
                _ => {
                    // Unless there was no search yet, or this was noted already, something
                    // advanced the sequence number without recording what it wrote.
                    state.invalidate(InvalidationCause::Other);
                    // The buffer cache skips the search if it did one for this
                    // sequence number already. Nothing may be derived from a
                    // search that did not take place.
                    let searches = state.last_requested != Some(current.number);
                    state.last_requested = Some(current.number);
                    state.searched = searches.then_some(current.number);
                    state.covered = current.writes;
                    // Ahead of the search, which is up to the caller.
                    state.submission = SubmissionSerial::latest();
                    self.publish_search(&state);
                    self.recording.store(searches, Ordering::Release);
                    return current.number;
                }
            }
        };

        // Many small writes tend to hit the same few pages.
        writes.sort_unstable();
        let mut buffers = Vec::new();
        let mut written = Vec::new();
        let mut done = 0u64;
        for &(address, size) in &writes {
            let end = address.saturating_add(size);
            let start = address.max(done);
            if start >= end {
                continue;
            }
            done = end;
            buffer_cache.find_physical_buffer_overlaps_into(start, end - start, &mut buffers);
            for buffer in buffers.iter().filter(|buffer| buffer.is_bda_exposed()) {
                let from = start.max(buffer.address());
                let to = end.min(buffer.end_address());
                if from < to {
                    written.push((Arc::clone(buffer), from, to - from));
                }
            }
        }
        Buffer::synchronize_bda_written_ranges(&written);

        // Hand the allocation back for the next writes.
        writes.clear();
        let mut state = self.state.lock();
        if state.writes.is_empty() {
            state.writes = writes;
        }
        searched
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_utils::MockRenderer;
    use crate::graphics_config::GraphicsConfig;
    use crate::memory::buffer::tests_support::make_test_deps;
    use crate::memory::{BufferStage, PteKind};
    use ryujinx_common::configuration::DirtyHacks;

    fn empty_cache() -> BufferCache {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        BufferCache::new(renderer, phys, ctx)
    }

    fn make_context() -> GpuContext<MockRenderer> {
        GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        )
    }

    #[test]
    fn recorded_writes_do_not_cause_another_search() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        let searched = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&context, &cache), searched);

        for _ in 0..3 {
            journal.record(0x1000, 0x10);
            journal.advance_sequence(&context);
            assert_ne!(context.sequence_number(), searched);
            assert_eq!(journal.prepare_bda_sync(&context, &cache), searched);
        }
    }

    #[test]
    fn unrecorded_sequence_changes_cause_another_search() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        journal.prepare_bda_sync(&context, &cache);

        // Both directly ahead of the search, and hidden behind a recorded write.
        for hidden in [false, true] {
            context.advance_sequence();
            if hidden {
                journal.advance_sequence(&context);
            }
            let current = context.sequence_number();
            assert_eq!(journal.prepare_bda_sync(&context, &cache), current);
        }
    }

    #[test]
    fn invalidation_causes_another_search() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        journal.prepare_bda_sync(&context, &cache);

        journal.advance_sequence(&context);
        journal.invalidate();
        let current = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&context, &cache), current);

        // The buffer cache ignores a second request for the same sequence number,
        // so that must not count as a search for the writes that follow.
        journal.invalidate();
        assert_eq!(journal.prepare_bda_sync(&context, &cache), current);
        journal.advance_sequence(&context);
        let current = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&context, &cache), current);
    }

    #[test]
    fn only_submissions_after_the_search_cause_another_one() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        // Both were queued by the time of the search, and only run afterwards.
        let queued = [SubmissionSerial::next(), SubmissionSerial::next()];
        let searched = context.sequence_number();
        journal.prepare_bda_sync(&context, &cache);
        for submission in queued {
            journal.begin_submission(submission);
            journal.advance_sequence(&context);
            assert_eq!(journal.prepare_bda_sync(&context, &cache), searched);
        }

        // Later searches that did not take place make no difference to that.
        let late = SubmissionSerial::next();
        journal.advance_sequence(&context);
        let current = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&context, &cache), searched);
        journal.begin_submission(late);
        assert_eq!(journal.prepare_bda_sync(&context, &cache), current);

        // The one that caused the search does not cause another.
        journal.begin_submission(late);
        journal.advance_sequence(&context);
        assert_eq!(journal.prepare_bda_sync(&context, &cache), current);
    }

    #[test]
    fn queued_submissions_do_not_hide_cpu_syncs() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        let queued = SubmissionSerial::next();
        journal.prepare_bda_sync(&context, &cache);
        journal.begin_submission(queued);

        // The commands waited for the CPU, which may have written more since.
        journal.invalidate();
        journal.advance_sequence(&context);
        journal.begin_submission(queued);
        let current = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&context, &cache), current);
    }

    #[test]
    fn new_frames_do_not_cause_another_search() {
        let context = Arc::new(make_context());
        let (journal, cache) = (GuestWriteJournal::default(), empty_cache());
        let searched = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&context, &cache), searched);

        // Neither on their own, nor ahead of or behind a recorded write.
        let present = || context.present(Box::new(|| {}));
        for _ in 0..3 {
            present();
            present();
            assert_ne!(context.sequence_number(), searched);
            assert_eq!(journal.prepare_bda_sync(&context, &cache), searched);
            journal.advance_sequence(&context);
            present();
            assert_eq!(journal.prepare_bda_sync(&context, &cache), searched);
        }

        // They do not hide a write that was not recorded, either.
        context.advance_sequence();
        present();
        let current = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&context, &cache), current);
    }

    #[test]
    fn only_syncpoints_signaled_by_others_cause_another_search() {
        const ID: u32 = 5;
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        let sync = SynchronizationManager::new();
        let is_search_due = || {
            journal.advance_sequence(&context);
            let current = context.sequence_number();
            journal.prepare_bda_sync(&context, &cache) == current
        };
        // There is no telling who made the increments ahead of the first wait.
        assert!(is_search_due());
        journal.increment_syncpoint(&sync, ID);
        journal.note_syncpoint_wait(&sync, ID);
        assert!(is_search_due());

        for _ in 0..3 {
            journal.increment_syncpoint(&sync, ID);
            journal.increment_syncpoint(&sync, ID);
            journal.note_syncpoint_wait(&sync, ID);
            assert!(!is_search_due(), "one channel waited for another");
        }

        // The CPU, another device, or a channel with a journal of its own.
        let stranger = GuestWriteJournal::default();
        let others: [&dyn Fn(); 2] = [
            &|| {
                sync.increment_syncpoint(ID);
            },
            &|| stranger.increment_syncpoint(&sync, ID),
        ];
        for signal in others {
            signal();
            assert!(!is_search_due(), "not waited for yet");
            // It still counts if one of the channels came after it.
            journal.increment_syncpoint(&sync, ID);
            journal.note_syncpoint_wait(&sync, ID);
            assert!(is_search_due());
            journal.increment_syncpoint(&sync, ID);
            journal.note_syncpoint_wait(&sync, ID);
            assert!(!is_search_due());

            // Every time, even if nothing happened since the last wait.
            signal();
            for _ in 0..2 {
                journal.note_syncpoint_wait(&sync, ID);
                assert!(is_search_due());
            }
        }

        // Each syncpoint is on its own.
        journal.note_syncpoint_wait(&sync, ID + 1);
        assert!(is_search_due());
    }

    #[test]
    fn syncpoint_waits_do_not_hide_new_submissions() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        let sync = SynchronizationManager::new();
        journal.increment_syncpoint(&sync, 0);
        journal.note_syncpoint_wait(&sync, 0);
        journal.prepare_bda_sync(&context, &cache);

        // The CPU wrote something for a channel that signals another one.
        journal.begin_submission(SubmissionSerial::next());
        journal.advance_sequence(&context);
        journal.increment_syncpoint(&sync, 0);
        journal.note_syncpoint_wait(&sync, 0);
        let current = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&context, &cache), current);
    }

    /// GPU VA that [`SemaphoreFixture`] maps, and the physical address of that.
    const SEMAPHORE_VA: u64 = 0x10_0000;
    const SEMAPHORE_PA: u64 = 0x4000;

    /// A journal with a search behind it, and memory for semaphores.
    struct SemaphoreFixture {
        journal: GuestWriteJournal,
        context: GpuContext<MockRenderer>,
        cache: BufferCache,
        memory: MemoryManager,
    }

    impl SemaphoreFixture {
        fn new() -> Self {
            let (renderer, phys, ctx) = make_test_deps(0x2_0000);
            let memory = MemoryManager::new(Box::new(Arc::clone(&phys)));
            memory.map(SEMAPHORE_PA, SEMAPHORE_VA, 0x1_4000, PteKind::Pitch);
            let fixture = Self {
                journal: GuestWriteJournal::default(),
                context: make_context(),
                cache: BufferCache::new(renderer, phys, ctx),
                memory,
            };
            fixture.is_search_due();
            fixture
        }

        /// Whether all buffers are searched next time, which this does.
        fn is_search_due(&self) -> bool {
            self.journal.advance_sequence(&self.context);
            let current = self.context.sequence_number();
            self.journal.prepare_bda_sync(&self.context, &self.cache) == current
        }

        fn write(&self, gpu_va: u64, payload: u64) {
            self.memory.write(gpu_va, &payload.to_le_bytes());
        }

        fn release(&self, gpu_va: u64, payload: u64) {
            self.write(gpu_va, payload);
            self.journal
                .record_semaphore_release(&self.memory, gpu_va, 16, payload);
        }

        fn acquire(&self, gpu_va: u64, expected: u32) {
            self.journal
                .note_semaphore_acquire(&self.memory, gpu_va, expected);
        }
    }

    #[test]
    fn gpu_released_semaphore_acquire_does_not_invalidate_journal() {
        let f = SemaphoreFixture::new();
        for payload in 1..4 {
            f.release(SEMAPHORE_VA, payload);
            // By any number of channels, some of which are late.
            f.acquire(SEMAPHORE_VA, payload as u32);
            f.acquire(SEMAPHORE_VA, payload as u32 - 1);
            assert!(!f.is_search_due(), "one channel waited for another");
        }

        // It is the same semaphore at another address, and counters wrap around.
        const OTHER_VA: u64 = SEMAPHORE_VA + 0x10_0000;
        f.memory.map(SEMAPHORE_PA, OTHER_VA, 0x1000, PteKind::Pitch);
        f.release(SEMAPHORE_VA, 1);
        f.acquire(OTHER_VA, u32::MAX);
        assert!(!f.is_search_due());

        // As are those with 64 bits.
        let payload = (3 << 32) | 5;
        f.release(SEMAPHORE_VA + 0x10, payload);
        f.acquire(SEMAPHORE_VA + 0x10, 5);
        assert!(!f.is_search_due());

        // The releases themselves are writes like any other.
        assert_eq!(f.journal.state.lock().writes, [] as [(u64, u64); 0]);
        f.release(SEMAPHORE_VA, 9);
        assert_eq!(f.journal.state.lock().writes, [(SEMAPHORE_PA, 16)]);
    }

    #[test]
    fn acquired_payload_is_not_mistaken_for_that_of_the_cpu_later_on() {
        let f = SemaphoreFixture::new();
        let signal_by_cpu = |gpu_va, payload| {
            f.write(gpu_va, 0);
            f.write(gpu_va, payload);
        };
        // Neither value of the semaphore tells that the CPU reset it in between.
        f.release(SEMAPHORE_VA, 1);
        f.acquire(SEMAPHORE_VA, 1);
        assert!(!f.is_search_due(), "one channel waited for another");
        signal_by_cpu(SEMAPHORE_VA, 1);
        f.acquire(SEMAPHORE_VA, 1);
        assert!(f.is_search_due(), "the release was acquired before");

        // Whether it is the CPU or a channel is up to the last one to signal it. The
        // second release is not skipped for having the same payload.
        for _ in 0..3 {
            for _ in 0..2 {
                f.release(SEMAPHORE_VA, 1);
                f.acquire(SEMAPHORE_VA, 1);
                assert!(!f.is_search_due());
            }
            signal_by_cpu(SEMAPHORE_VA, 1);
            f.acquire(SEMAPHORE_VA, 1);
            assert!(f.is_search_due());
        }

        // Same for the lower half of 64 bits.
        let payload = (7 << 32) | 1;
        f.release(SEMAPHORE_VA, payload);
        f.acquire(SEMAPHORE_VA, 1);
        assert!(!f.is_search_due());
        signal_by_cpu(SEMAPHORE_VA, payload);
        f.acquire(SEMAPHORE_VA, 1);
        assert!(f.is_search_due());
    }

    #[test]
    fn acquires_are_remembered_outside_of_the_hot_slots() {
        let f = SemaphoreFixture::new();
        let slot = hot_semaphore_slot(SEMAPHORE_PA);
        let offset = (4..0x1_4000)
            .step_by(4)
            .find(|offset| hot_semaphore_slot(SEMAPHORE_PA + offset) == slot)
            .expect("colliding hot semaphore slot");
        let evict = || {
            f.release(SEMAPHORE_VA + offset, 9);
            assert_eq!(f.journal.read_hot_semaphore(SEMAPHORE_PA), None);
        };
        // Evicted after the acquire, and before it.
        for evict_first in [false, true] {
            f.release(SEMAPHORE_VA, 1);
            if evict_first {
                evict();
            }
            f.acquire(SEMAPHORE_VA, 1);
            assert!(!f.is_search_due());
            if !evict_first {
                evict();
            }
            let released = f.journal.state.lock().gpu_semaphores[&SEMAPHORE_PA];
            assert!(released.is_acquired);

            f.acquire(SEMAPHORE_VA, 0);
            assert!(!f.is_search_due(), "is late");
            f.acquire(SEMAPHORE_VA, 1);
            assert!(f.is_search_due());
        }
    }

    #[test]
    fn cpu_modified_semaphore_acquire_invalidates_journal() {
        let f = SemaphoreFixture::new();
        // Nobody released it.
        f.write(SEMAPHORE_VA, 1);
        f.acquire(SEMAPHORE_VA, 1);
        assert!(f.is_search_due());

        // The CPU did so after the GPU.
        f.release(SEMAPHORE_VA, 2);
        f.write(SEMAPHORE_VA, 3);
        f.acquire(SEMAPHORE_VA, 3);
        assert!(f.is_search_due());
        // In the upper half of 64 bits.
        f.release(SEMAPHORE_VA, (1 << 32) | 5);
        f.write(SEMAPHORE_VA, (2 << 32) | 5);
        f.acquire(SEMAPHORE_VA, 5);
        assert!(f.is_search_due());

        // What the GPU released it with is not enough.
        f.release(SEMAPHORE_VA, 6);
        f.acquire(SEMAPHORE_VA, 7);
        assert!(f.is_search_due());

        // The CPU made it look like that again, after it was seen to have changed.
        f.release(SEMAPHORE_VA, 8);
        f.write(SEMAPHORE_VA, 0);
        f.acquire(SEMAPHORE_VA, 0);
        assert!(f.is_search_due());
        f.write(SEMAPHORE_VA, 8);
        f.acquire(SEMAPHORE_VA, 8);
        assert!(f.is_search_due());

        // There is nothing to compare with.
        f.release(SEMAPHORE_VA, 9);
        f.acquire(SEMAPHORE_VA + 0x10_0000, 9);
        assert!(f.is_search_due());
        f.release(SEMAPHORE_VA, 9);
        f.memory.unmap(SEMAPHORE_VA, 0x1000);
        f.acquire(SEMAPHORE_VA, 9);
        assert!(f.is_search_due());
    }

    /// Releases are remembered no matter what happened to the search, as whoever acquires
    /// the semaphore later on does not have to see more than whoever released it.
    #[test]
    fn released_semaphores_outlive_searches_and_invalidations() {
        let f = SemaphoreFixture::new();
        // Released before something else has all buffers searched again.
        f.release(SEMAPHORE_VA, 1);
        f.journal.invalidate();
        assert!(f.is_search_due());
        f.acquire(SEMAPHORE_VA, 1);
        assert!(!f.is_search_due(), "released before the search");

        // Released while that is still due.
        f.journal.invalidate();
        assert!(!f.journal.recording.load(Ordering::Relaxed));
        f.release(SEMAPHORE_VA, 2);
        assert_eq!(f.journal.state.lock().writes, [] as [(u64, u64); 0]);
        assert!(f.is_search_due());
        f.acquire(SEMAPHORE_VA, 2);
        assert!(!f.is_search_due(), "released without a search to add to");

        // What the CPU wrote since is still told apart.
        f.journal.invalidate();
        assert!(f.is_search_due());
        f.write(SEMAPHORE_VA, 3);
        f.acquire(SEMAPHORE_VA, 3);
        assert!(f.is_search_due());
    }

    #[test]
    fn invalidations_are_counted_by_cause() {
        let f = SemaphoreFixture::new();
        let sync = SynchronizationManager::new();
        let causes: [&dyn Fn(); 4] = [
            &|| f.journal.begin_submission(SubmissionSerial::next()),
            &|| f.acquire(SEMAPHORE_VA, 0),
            &|| {
                let _ = f.journal.note_syncpoint_wait(&sync, 1);
            },
            &|| f.context.advance_sequence(),
        ];
        for (index, cause) in causes.into_iter().enumerate() {
            let before = invalidation_counts()[index];
            cause();
            assert!(f.is_search_due());
            // Other tests may be running at the same time.
            assert!(invalidation_counts()[index] > before, "cause {index}");
        }
    }

    #[test]
    fn only_so_many_released_semaphores_are_remembered() {
        let f = SemaphoreFixture::new();
        let semaphore = |i: usize| SEMAPHORE_VA + i as u64 * 16;
        for i in 0..MAX_RELEASED_SEMAPHORES {
            f.release(semaphore(i), 1);
        }
        f.release(semaphore(0), 2);
        f.acquire(semaphore(0), 2);
        f.acquire(semaphore(MAX_RELEASED_SEMAPHORES - 1), 1);
        assert!(!f.is_search_due());

        f.release(semaphore(MAX_RELEASED_SEMAPHORES), 1);
        assert_eq!(f.journal.state.lock().gpu_semaphores.len(), 1);
        f.acquire(semaphore(MAX_RELEASED_SEMAPHORES), 1);
        assert!(!f.is_search_due());
        f.acquire(semaphore(0), 2);
        assert!(f.is_search_due());
    }

    #[test]
    fn too_many_writes_cause_another_search() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        journal.prepare_bda_sync(&context, &cache);
        for i in 0..=MAX_RECORDED_WRITES as u64 {
            journal.record(i * 0x2000, 0x10);
        }
        journal.advance_sequence(&context);
        let current = context.sequence_number();
        assert_eq!(journal.prepare_bda_sync(&context, &cache), current);
    }

    #[test]
    fn alternating_writes_coalesce_instead_of_invalidating() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        let searched = context.sequence_number();
        journal.prepare_bda_sync(&context, &cache);

        // Alternating writes across 4 non-adjacent pages bypass last-entry merging
        // and exceed MAX_RECORDED_WRITES, but sort+coalesce collapses them to 4.
        let pages = [0x1000u64, 0x3000, 0x5000, 0x7000];
        for i in 0..(MAX_RECORDED_WRITES * 2) {
            let page = pages[i % pages.len()];
            let off = ((i / pages.len()) as u64 & 0xFF) * 8;
            journal.record(page + off, 8);
        }
        assert!(journal.state.lock().writes.len() <= pages.len() * 2);
        journal.advance_sequence(&context);
        assert_eq!(journal.prepare_bda_sync(&context, &cache), searched);
    }

    #[test]
    fn neighboring_writes_are_coalesced() {
        let (journal, context, cache) =
            (GuestWriteJournal::default(), make_context(), empty_cache());
        let searched = context.sequence_number();
        journal.prepare_bda_sync(&context, &cache);
        let recorded = || journal.state.lock().writes.clone();

        // A burst across several pages, one write right after the other.
        for i in 0..2 * MAX_RECORDED_WRITES as u64 {
            journal.record(0x10_0000 + i * 4, 4);
        }
        let burst = (0x10_0000, 8 * MAX_RECORDED_WRITES as u64);
        assert_eq!(recorded(), [burst]);

        // Elsewhere in the same page, in either direction, and overlapping.
        journal.record(0x5800, 0x10);
        journal.record(0x5F00, 0x10);
        journal.record(0x5100, 0x10);
        journal.record(0x5F08, 0x10);
        assert_eq!(recorded(), [burst, (0x5100, 0xE18)]);

        // The next page is another matter unless the writes adjoin.
        journal.record(0x6010, 0x10);
        journal.record(0x7000, 0x10);
        journal.record(0x6FF0, 0x10);
        assert_eq!(
            recorded(),
            [burst, (0x5100, 0xE18), (0x6010, 0x10), (0x6FF0, 0x20)]
        );

        journal.advance_sequence(&context);
        assert_eq!(journal.prepare_bda_sync(&context, &cache), searched);
    }

    #[test]
    fn recorded_writes_are_uploaded_to_exposed_buffers() {
        let (renderer, phys, ctx) = make_test_deps(0x10000);
        let mut cache = BufferCache::new(renderer.clone(), Arc::clone(&phys), ctx);
        for address in [0x1000, 0x4000] {
            cache.create_buffer(address, 0x2000, BufferStage::None);
        }
        let exposed = cache.find_buffer_arc(0x1000, 0x2000).expect("buffer");
        let other = cache.find_buffer_arc(0x4000, 0x2000).expect("buffer");
        cache.expose_buffer_to_bda(&exposed);

        let context = make_context();
        let journal = GuestWriteJournal::default();
        let searched = journal.prepare_bda_sync(&context, &cache);
        cache.synchronize_bda_buffers(searched);

        // One write that is only tracked, one that spans both pages of the buffer.
        phys.write_tracked_resource(0x1010, &[0xAA; 4]);
        journal.record(0x1010, 4);
        phys.write_tracked_resource(0x1FFE, &[0xBB; 4]);
        journal.record(0x1FFE, 4);
        phys.write_tracked_resource(0x4000, &[0xCC; 4]);
        journal.record(0x4000, 4);
        journal.advance_sequence(&context);

        let sequence = journal.prepare_bda_sync(&context, &cache);
        assert_eq!(sequence, searched);
        cache.synchronize_bda_buffers(sequence);
        assert_eq!(
            renderer.get_buffer_data(exposed.handle(), 0x10, 4),
            [0xAA; 4]
        );
        assert_eq!(
            renderer.get_buffer_data(exposed.handle(), 0xFFE, 4),
            [0xBB; 4]
        );
        // Not within reach of the shader, so left to whoever binds it.
        assert_eq!(renderer.get_buffer_data(other.handle(), 0, 4), [0; 4]);
    }

    #[test]
    fn journals_are_shared_per_buffer_cache() {
        let first = Arc::new(Mutex::new(empty_cache()));
        let second = Arc::new(Mutex::new(empty_cache()));
        let journal = GuestWriteJournal::for_buffer_cache(&first);
        assert!(Arc::ptr_eq(
            &journal,
            &GuestWriteJournal::for_buffer_cache(&first)
        ));
        assert!(!Arc::ptr_eq(
            &journal,
            &GuestWriteJournal::for_buffer_cache(&second)
        ));
    }

    #[test]
    fn note_submission_begun_advances_monotonically() {
        let journal = GuestWriteJournal::default();
        let s1 = SubmissionSerial::next();
        let s2 = SubmissionSerial::next();
        assert!(journal.note_submission_begun(s1));
        assert!(!journal.note_submission_begun(s1));
        assert!(journal.note_submission_begun(s2));
        assert!(!journal.note_submission_begun(s1));
        assert!(!journal.note_submission_begun(s2));
    }

    #[test]
    fn record_physical_batch_coalesces_and_skips_unmapped_or_empty() {
        let context = make_context();
        let cache = empty_cache();
        let journal = GuestWriteJournal::default();
        assert!(!journal.is_recording());
        journal.record_physical_batch(&[(0x1000, 16)]);
        assert_eq!(journal.state.lock().writes, [] as [(u64, u64); 0]);

        let _ = journal.prepare_bda_sync(&context, &cache);
        assert!(journal.is_recording());

        journal.record_physical_batch(&[
            (PTE_UNMAPPED, 16),
            (0x2000, 0),
            (0x3010, 16),
            (0x3020, 16),
            (0x5000, 16),
        ]);
        let writes = journal.state.lock().writes.clone();
        assert_eq!(writes, [(0x3010, 32), (0x5000, 16)]);
        assert!(journal.has_pending_writes.load(Ordering::Acquire));
    }

    #[test]
    fn note_syncpoint_wait_returns_false_for_gpu_origin_and_true_for_cpu_or_unknown() {
        const ID: u32 = 7;
        let journal = GuestWriteJournal::default();
        let stranger = GuestWriteJournal::default();
        let sync = SynchronizationManager::new();

        // First wait on a syncpoint is unknown (prior increments may be CPU).
        journal.increment_syncpoint(&sync, ID);
        assert!(journal.note_syncpoint_wait(&sync, ID));

        // Subsequent GPU-origin increments on the same journal return `false`.
        for _ in 0..3 {
            journal.increment_syncpoint(&sync, ID);
            assert!(!journal.note_syncpoint_wait(&sync, ID));
        }

        // Guest CPU increment returns `true`, even if followed by a GPU increment
        // before the wait, and stays `true` until a fresh GPU-only run is established.
        sync.increment_syncpoint(ID);
        journal.increment_syncpoint(&sync, ID);
        assert!(journal.note_syncpoint_wait(&sync, ID));
        journal.increment_syncpoint(&sync, ID);
        assert!(!journal.note_syncpoint_wait(&sync, ID));

        // Repeated waits on a CPU-origin run continue to return `true`.
        sync.increment_syncpoint(ID);
        assert!(journal.note_syncpoint_wait(&sync, ID));
        assert!(journal.note_syncpoint_wait(&sync, ID));

        // Increment by an unrelated journal also returns `true`.
        journal.increment_syncpoint(&sync, ID);
        assert!(journal.note_syncpoint_wait(&sync, ID));
        journal.increment_syncpoint(&sync, ID);
        assert!(!journal.note_syncpoint_wait(&sync, ID));
        stranger.increment_syncpoint(&sync, ID);
        assert!(journal.note_syncpoint_wait(&sync, ID));

        // Unseen syncpoint ID always returns `true`.
        assert!(journal.note_syncpoint_wait(&sync, ID + 1));
    }

    /// What is known about a semaphore right after its release.
    fn released(payload: u64) -> Option<ReleasedSemaphore> {
        Some(ReleasedSemaphore::new(payload))
    }

    #[test]
    fn record_semaphore_release_hot_slot_updates_and_eviction_keep_map_consistent() {
        let context = make_context();
        let cache = empty_cache();
        let journal = GuestWriteJournal::default();

        // Start recording so `record_semaphore_release_pa` exercises both the
        // locked hot-slot update path (when recording size grows) and the
        // lock-free hot-slot update path + eviction write-back.
        let _ = journal.prepare_bda_sync(&context, &cache);
        let pa1 = 0x1000u64;
        let slot1 = hot_semaphore_slot(pa1);
        let pa2 = (1u64..=8192)
            .map(|k| pa1 + k * 4)
            .find(|&p| hot_semaphore_slot(p) == slot1)
            .expect("colliding hot semaphore slot");

        // Initial install into `gpu_semaphores` + hot slot.
        journal.record_semaphore_release_pa(pa1, 4, 10);
        assert_eq!(journal.read_hot_semaphore(pa1), released(10));
        assert_eq!(
            journal.state.lock().gpu_semaphores.get(&pa1).copied(),
            released(10)
        );

        // Locked path (`size` grows 4 -> 16, so epoch_ok is false) must update
        // BOTH the hot slot AND `state.gpu_semaphores`.
        journal.record_semaphore_release_pa(pa1, 16, 20);
        assert_eq!(journal.read_hot_semaphore(pa1), released(20));
        assert_eq!(
            journal.state.lock().gpu_semaphores.get(&pa1).copied(),
            released(20)
        );

        // Lock-free fast path (`size` <= recorded_size) updates hot slot to 30;
        // colliding install of `pa2` must flush 30 back into `state.gpu_semaphores`.
        journal.record_semaphore_release_pa(pa1, 16, 30);
        assert_eq!(journal.read_hot_semaphore(pa1), released(30));
        journal.record_semaphore_release_pa(pa2, 4, 99);
        assert_eq!(journal.read_hot_semaphore(pa1), None);
        assert_eq!(journal.read_hot_semaphore(pa2), released(99));
        assert_eq!(
            journal.state.lock().gpu_semaphores.get(&pa1).copied(),
            released(30)
        );
        assert_eq!(
            journal.state.lock().gpu_semaphores.get(&pa2).copied(),
            released(99)
        );
    }

    #[test]
    fn hot_epoch_clear_invalidates_all_slots_in_o1_and_allows_reuse() {
        const { assert!(MAX_RELEASED_SEMAPHORES == 4096) };
        const { assert!(HOT_SEMAPHORE_SLOTS == 4096) };

        let journal = GuestWriteJournal::default();
        let epoch_before = journal.hot_epoch.load(Ordering::Acquire);
        journal.record_semaphore_release_pa(0x1000, 16, 11);
        journal.record_semaphore_release_pa(0x2000, 16, 22);
        assert_eq!(journal.read_hot_semaphore(0x1000), released(11));
        assert_eq!(journal.read_hot_semaphore(0x2000), released(22));

        // O(1) epoch bump invalidates every slot without touching slot PAs.
        {
            let mut state = journal.state.lock();
            state.gpu_semaphores.clear();
            journal.clear_all_hot_semaphores();
        }
        assert_eq!(journal.hot_epoch.load(Ordering::Acquire), epoch_before + 1);
        assert_eq!(journal.read_hot_semaphore(0x1000), None);
        assert_eq!(journal.read_hot_semaphore(0x2000), None);

        // Re-installing in the new epoch succeeds cleanly without resurrecting old payloads.
        journal.record_semaphore_release_pa(0x1000, 16, 33);
        assert_eq!(journal.read_hot_semaphore(0x1000), released(33));
        assert_eq!(journal.read_hot_semaphore(0x2000), None);
        assert_eq!(
            journal.state.lock().gpu_semaphores.get(&0x1000).copied(),
            released(33)
        );
        assert!(!journal.state.lock().gpu_semaphores.contains_key(&0x2000));
    }
}
