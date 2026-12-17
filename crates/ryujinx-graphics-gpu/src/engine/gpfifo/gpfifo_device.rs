// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU FIFO command buffer device.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.GPFifo.GPFifoDevice`.
//!
//! The FIFO device manages a concurrent queue of command buffers submitted
//! by GPU channels.  The main GPU thread calls `GPFifoDevice::dispatch_calls`
//! in a loop to drain the queue and process commands.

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
}

impl CommandBuffer {
    /// Reads command words from GPU memory.
    fn get_words(mm: &MemoryManager, address: u64, count: u32, flush: bool) -> Vec<i32> {
        let byte_count = count as usize * 4;
        let bytes = if flush {
            mm.get_span(address, byte_count, true)
        } else {
            mm.get_span(address, byte_count, false)
        };

        // Reinterpret bytes as little-endian i32s.
        bytes
            .chunks_exact(4)
            .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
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

    /// Returns the command words, moving pre-fetched words without cloning or
    /// reading lazily from GPU memory.
    fn into_words(self, mm: &MemoryManager, flush: bool) -> Vec<i32> {
        if let Some(words) = self.words {
            words
        } else {
            Self::get_words(mm, self.entry_address, self.entry_count, flush)
        }
    }
}

// ---------------------------------------------------------------------------
// Processor trait
// ---------------------------------------------------------------------------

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
        }
    }

    /// Pushes GPU FIFO entries from a channel.
    ///
    /// Entries before the first barrier are eagerly prefetched into host memory.
    pub fn push_entries(&self, processor: Arc<dyn FifoProcessor>, entries: &[u64]) {
        let mm = processor.memory_manager();
        let mut before_barrier = true;

        for &raw_entry in entries {
            // Reinterpret u64 as GpEntry (two u32 words, little-endian).
            let entry = GpEntry {
                entry0: raw_entry as u32,
                entry1: (raw_entry >> 32) as u32,
            };
            let mut cb = Self::create_command_buffer(Arc::clone(&processor), entry);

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
        if !self.command_buffer_queue.is_empty() {
            return true;
        }

        let deadline = Instant::now() + timeout;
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
    }

    /// Dispatches all queued command buffers.
    ///
    /// `run_deferred` is called once at the start to execute any pending
    /// deferred actions (typically from `GpuContext::run_deferred_actions`).
    pub fn dispatch_calls(&self, run_deferred: &dyn Fn()) {
        run_deferred();

        while self.ib_enable && !self.interrupt.load(Ordering::Acquire) {
            let Some(entry) = self.command_buffer_queue.pop() else {
                break;
            };

            let flush_command_buffer;
            let skips = self.flush_skips.load(Ordering::Acquire);
            if skips != 0 {
                self.flush_skips.fetch_sub(1, Ordering::AcqRel);
                flush_command_buffer = false;
            } else {
                flush_command_buffer = true;
            }

            let processor = Arc::clone(&entry.processor);
            let entry_address = entry.entry_address;
            let words = entry.into_words(processor.memory_manager(), flush_command_buffer);

            // Detect channel switch and force all state dirty.
            {
                let entry_ptr: *const dyn FifoProcessor = &*processor;
                let mut prev = self.prev_channel_processor.lock();
                let switched = prev.is_none_or(|p| !std::ptr::eq(p, entry_ptr));
                if switched {
                    *prev = Some(entry_ptr);
                    processor.force_all_dirty();
                }
            }

            processor.process(entry_address, &words);
        }

        self.interrupt.store(false, Ordering::Release);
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

        dev.dispatch_calls(&|| {});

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

        dev.dispatch_calls(&|| {});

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

        dev.dispatch_calls(&|| {});

        // Only first entry triggers dirty.
        assert_eq!(proc.force_dirty_count.load(Ordering::SeqCst), 1);
        assert_eq!(proc.process_count.load(Ordering::SeqCst), 2);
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
        dev.dispatch_calls(&|| {});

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

        dev.dispatch_calls(&|| {});

        // All 3 processed, flush_skips decremented to 0.
        assert_eq!(proc.process_count.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn deferred_actions_run_first() {
        let dev = GPFifoDevice::new();
        let ran = Arc::new(AtomicBool::new(false));
        let ran_clone = ran.clone();

        dev.dispatch_calls(&move || {
            ran_clone.store(true, Ordering::SeqCst);
        });

        assert!(ran.load(Ordering::SeqCst));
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
