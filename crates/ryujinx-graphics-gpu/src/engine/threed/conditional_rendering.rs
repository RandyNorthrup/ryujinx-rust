// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Conditional rendering helpers.
//!
//! Checks whether draws and clears should be performed based on
//! GPU counter conditions.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.Threed.ConditionalRendering`.

use ryujinx_graphics_gal::{CounterEvent, Pipeline};

use crate::engine::conditional_render_enabled::ConditionalRenderEnabled;
use crate::engine::threed::state_enums::Condition;
use crate::engine::types::GpuVa;
use crate::memory::MemoryManager;

/// Evaluates whether rendering should proceed based on a conditional
/// rendering condition and the counter values at `address`, using hardware
/// conditional rendering on `pipeline` when an in-flight GPU counter query is
/// pending (zero CPU stalls!).
///
/// `on_counter_write` receives the GPU virtual address of every counter record
/// that the evaluation writes to guest memory.
#[must_use]
pub fn get_render_enable_with_pipeline<P: Pipeline>(
    pipeline: &P,
    memory_manager: &MemoryManager,
    address: GpuVa,
    condition: Condition,
    on_counter_write: &mut dyn FnMut(u64),
) -> ConditionalRenderEnabled {
    evaluate(
        Some(pipeline),
        memory_manager,
        address,
        condition,
        on_counter_write,
    )
}

/// Evaluates whether rendering should proceed based on a conditional
/// rendering condition and the counter values at `address` (CPU fallback path
/// without a host pipeline).
#[must_use]
pub fn get_render_enable(
    memory_manager: &MemoryManager,
    address: GpuVa,
    condition: Condition,
) -> ConditionalRenderEnabled {
    evaluate::<crate::null_renderer::NullPipeline>(
        None,
        memory_manager,
        address,
        condition,
        &mut |_| {},
    )
}

/// Evaluates `condition`, on the host if `pipeline` supports it.
fn evaluate<P: Pipeline>(
    pipeline: Option<&P>,
    memory_manager: &MemoryManager,
    address: GpuVa,
    condition: Condition,
    on_counter_write: &mut dyn FnMut(u64),
) -> ConditionalRenderEnabled {
    let gpu_va = address.pack();
    match condition {
        Condition::Always => ConditionalRenderEnabled::True,
        Condition::Never => ConditionalRenderEnabled::False,
        Condition::ResultNonZero => {
            counter_non_zero(pipeline, memory_manager, gpu_va, on_counter_write)
        }
        Condition::Equal | Condition::NotEqual => counter_compare(
            pipeline,
            memory_manager,
            gpu_va,
            matches!(condition, Condition::Equal),
            on_counter_write,
        ),
    }
}

/// The result of a condition that was evaluated on the CPU.
const fn render_if(condition_met: bool) -> ConditionalRenderEnabled {
    if condition_met {
        ConditionalRenderEnabled::True
    } else {
        ConditionalRenderEnabled::False
    }
}

/// Waits for the result of `evt`, unless it is known by now.
///
/// Used once the host rejected the counter, during which the query may have
/// finished. Flushing it would submit and wait for work that is not needed.
fn wait_for_result(evt: &dyn CounterEvent) {
    if evt.poll_result().is_none() {
        evt.flush();
    }
}

/// Checks if the counter value at `gpu_va` is non-zero.
///
/// Fast path 1: if a pending GPU counter event has already retired (`poll_result`),
/// evaluates immediately on CPU with zero GPU wait.
/// Fast path 2: if still in flight on GPU, arms `VK_EXT_conditional_rendering`
/// on `pipeline` (`ConditionalRenderEnabled::Host`) with zero CPU stall.
/// Fallback: flushes the counter and reads guest memory directly.
fn counter_non_zero<P: Pipeline>(
    pipeline: Option<&P>,
    memory_manager: &MemoryManager,
    gpu_va: u64,
    on_counter_write: &mut dyn FnMut(u64),
) -> ConditionalRenderEnabled {
    if let Some(evt) = find_event(memory_manager, gpu_va) {
        if let Some(val) = evt.poll_result() {
            memory_manager.flush_counter_writeback_at(gpu_va, on_counter_write);
            return render_if(val != 0);
        }
        if let Some(p) = pipeline {
            if p.try_host_conditional_rendering_dyn_value(evt.as_ref(), 0, false) {
                return ConditionalRenderEnabled::Host;
            }
        }
        wait_for_result(evt.as_ref());
        memory_manager.flush_counter_writeback_at(gpu_va, on_counter_write);
    } else {
        memory_manager.flush_counter_writeback_at(gpu_va, on_counter_write);
    }
    if !memory_manager.is_mapped(gpu_va) {
        return ConditionalRenderEnabled::False;
    }
    let value: u64 = unsafe { memory_manager.read_val(gpu_va, true) };
    render_if(value != 0)
}

/// Compares two counter values at `gpu_va` and `gpu_va + 16`.
fn counter_compare<P: Pipeline>(
    pipeline: Option<&P>,
    memory_manager: &MemoryManager,
    gpu_va: u64,
    is_equal: bool,
    on_counter_write: &mut dyn FnMut(u64),
) -> ConditionalRenderEnabled {
    let evt = find_event(memory_manager, gpu_va);
    let evt2 = find_event(memory_manager, gpu_va + 16);

    // Zero-stall fast path: both operands already known without flushing GPU.
    match (&evt, &evt2) {
        (Some(e1), Some(e2)) => {
            if let (Some(x), Some(y)) = (e1.poll_result(), e2.poll_result()) {
                memory_manager.flush_counter_writeback_at(gpu_va, &mut *on_counter_write);
                memory_manager.flush_counter_writeback_at(gpu_va + 16, on_counter_write);
                return render_if((x == y) == is_equal);
            }
            if let Some(p) = pipeline {
                if p.try_host_conditional_rendering_dyn_event(e1.as_ref(), e2.as_ref(), is_equal) {
                    return ConditionalRenderEnabled::Host;
                }
            }
        }
        (Some(e1), None) => {
            memory_manager.flush_counter_writeback_at(gpu_va + 16, &mut *on_counter_write);
            let y: u64 = unsafe { memory_manager.read_val(gpu_va + 16, true) };
            if let Some(x) = e1.poll_result() {
                memory_manager.flush_counter_writeback_at(gpu_va, on_counter_write);
                return render_if((x == y) == is_equal);
            }
            if let Some(p) = pipeline {
                if p.try_host_conditional_rendering_dyn_value(e1.as_ref(), y, is_equal) {
                    return ConditionalRenderEnabled::Host;
                }
            }
        }
        (None, Some(e2)) => {
            memory_manager.flush_counter_writeback_at(gpu_va, &mut *on_counter_write);
            let x: u64 = unsafe { memory_manager.read_val(gpu_va, true) };
            if let Some(y) = e2.poll_result() {
                memory_manager.flush_counter_writeback_at(gpu_va + 16, on_counter_write);
                return render_if((x == y) == is_equal);
            }
            if let Some(p) = pipeline {
                if p.try_host_conditional_rendering_dyn_value(e2.as_ref(), x, is_equal) {
                    return ConditionalRenderEnabled::Host;
                }
            }
        }
        (None, None) => {}
    }

    for event in [&evt, &evt2].into_iter().flatten() {
        wait_for_result(event.as_ref());
    }
    memory_manager.flush_counter_writeback_at(gpu_va, &mut *on_counter_write);
    memory_manager.flush_counter_writeback_at(gpu_va + 16, on_counter_write);

    let x: u64 = unsafe { memory_manager.read_val(gpu_va, true) };
    let y: u64 = unsafe { memory_manager.read_val(gpu_va + 16, true) };
    render_if((x == y) == is_equal)
}

/// Looks up a counter event at the given GPU virtual address.
fn find_event(
    memory_manager: &MemoryManager,
    gpu_va: u64,
) -> Option<std::sync::Arc<dyn CounterEvent>> {
    memory_manager.counter_cache().find_event(gpu_va)
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{PhysicalMemoryOps, PteKind};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct SimpleMem {
        data: std::sync::Mutex<Vec<u8>>,
    }

    impl PhysicalMemoryOps for SimpleMem {
        fn read(&self, pa: u64, buf: &mut [u8]) {
            let d = self.data.lock().unwrap();
            let s = pa as usize;
            let e = (s + buf.len()).min(d.len());
            buf[..e - s].copy_from_slice(&d[s..e]);
        }
        fn read_tracked(&self, pa: u64, d: &mut [u8]) {
            self.read(pa, d);
        }
        fn get_span(&self, pa: u64, size: usize, _: bool) -> Vec<u8> {
            let d = self.data.lock().unwrap();
            let s = pa as usize;
            let e = (s + size).min(d.len());
            d[s..e].to_vec()
        }
        fn write(&self, pa: u64, buf: &[u8]) {
            let mut d = self.data.lock().unwrap();
            let s = pa as usize;
            let e = (s + buf.len()).min(d.len());
            d[s..e].copy_from_slice(&buf[..e - s]);
        }
        fn write_tracked_resource(&self, pa: u64, d: &[u8]) {
            self.write(pa, d);
        }
        fn write_untracked(&self, pa: u64, d: &[u8]) {
            self.write(pa, d);
        }
        fn write_with_redundancy_check(&self, pa: u64, d: &[u8]) -> bool {
            self.write(pa, d);
            true
        }
        fn is_mapped(&self, pa: u64) -> bool {
            (pa as usize) < self.data.lock().unwrap().len()
        }
    }

    fn make_mm_with_counter(value: u64, gpu_va: u64) -> MemoryManager {
        let mut mem_data = vec![0u8; 0x10000];
        let offset = gpu_va as usize;
        mem_data[offset..offset + 8].copy_from_slice(&value.to_ne_bytes());
        let phys = Box::new(SimpleMem {
            data: std::sync::Mutex::new(mem_data),
        });
        let mm = MemoryManager::new(phys);
        mm.map(gpu_va, gpu_va, 0x1000, PteKind::Pitch);
        mm
    }

    #[test]
    fn always_returns_true() {
        let mm = make_mm_with_counter(0, 0x1000);
        let addr = GpuVa {
            high: 0,
            low: 0x1000,
        };
        assert_eq!(
            get_render_enable(&mm, addr, Condition::Always),
            ConditionalRenderEnabled::True
        );
    }

    #[test]
    fn never_returns_false() {
        let mm = make_mm_with_counter(0, 0x1000);
        let addr = GpuVa {
            high: 0,
            low: 0x1000,
        };
        assert_eq!(
            get_render_enable(&mm, addr, Condition::Never),
            ConditionalRenderEnabled::False
        );
    }

    #[test]
    fn result_non_zero_false_when_zero_and_no_event() {
        let mm = make_mm_with_counter(0, 0x1000);
        let addr = GpuVa {
            high: 0,
            low: 0x1000,
        };
        // No event registered -> False
        assert_eq!(
            get_render_enable(&mm, addr, Condition::ResultNonZero),
            ConditionalRenderEnabled::False,
        );
    }

    #[test]
    fn equal_condition_with_matching_values() {
        // Write same value at gpu_va and gpu_va+16.
        let mut mem_data = vec![0u8; 0x10000];
        let val: u64 = 42;
        mem_data[0x1000..0x1008].copy_from_slice(&val.to_ne_bytes());
        mem_data[0x1010..0x1018].copy_from_slice(&val.to_ne_bytes());
        let phys = Box::new(SimpleMem {
            data: std::sync::Mutex::new(mem_data),
        });
        let mm = MemoryManager::new(phys);
        mm.map(0x1000, 0x1000, 0x1000, PteKind::Pitch);

        let addr = GpuVa {
            high: 0,
            low: 0x1000,
        };
        assert_eq!(
            get_render_enable(&mm, addr, Condition::Equal),
            ConditionalRenderEnabled::True,
        );
    }

    #[test]
    fn equal_condition_with_different_values() {
        let mut mem_data = vec![0u8; 0x10000];
        let val1: u64 = 42;
        let val2: u64 = 99;
        mem_data[0x1000..0x1008].copy_from_slice(&val1.to_ne_bytes());
        mem_data[0x1010..0x1018].copy_from_slice(&val2.to_ne_bytes());
        let phys = Box::new(SimpleMem {
            data: std::sync::Mutex::new(mem_data),
        });
        let mm = MemoryManager::new(phys);
        mm.map(0x1000, 0x1000, 0x1000, PteKind::Pitch);

        let addr = GpuVa {
            high: 0,
            low: 0x1000,
        };
        assert_eq!(
            get_render_enable(&mm, addr, Condition::Equal),
            ConditionalRenderEnabled::False,
        );
    }

    #[test]
    fn not_equal_condition() {
        let mut mem_data = vec![0u8; 0x10000];
        let val1: u64 = 10;
        let val2: u64 = 20;
        mem_data[0x1000..0x1008].copy_from_slice(&val1.to_ne_bytes());
        mem_data[0x1010..0x1018].copy_from_slice(&val2.to_ne_bytes());
        let phys = Box::new(SimpleMem {
            data: std::sync::Mutex::new(mem_data),
        });
        let mm = MemoryManager::new(phys);
        mm.map(0x1000, 0x1000, 0x1000, PteKind::Pitch);

        let addr = GpuVa {
            high: 0,
            low: 0x1000,
        };
        assert_eq!(
            get_render_enable(&mm, addr, Condition::NotEqual),
            ConditionalRenderEnabled::True,
        );
    }

    /// A counter event that resolves to a fixed value.
    struct ResolvableCounter {
        result: u64,
    }

    impl CounterEvent for ResolvableCounter {
        fn invalid(&self) -> bool {
            false
        }
        fn set_invalid(&self, _: bool) {}
        fn reserve_for_host_access(&self) -> bool {
            false
        }
        fn flush(&self) {}
        fn poll_result(&self) -> Option<u64> {
            Some(self.result)
        }
    }

    #[test]
    fn result_non_zero_reads_the_written_back_counter_value() {
        use std::sync::Arc;

        // Memory at the counter's GPU VA starts at 0; the resolved non-zero
        // value reaches it only through the write-back sweep that
        // `counter_non_zero` now triggers after flushing.
        let mm = make_mm_with_counter(0, 0x1000);

        // `CounterCache::find_event` skips an index-0 match (a faithful C#
        // quirk), so place a lower-address entry first; the real counter then
        // sits at index 1 and is found.
        mm.counter_cache()
            .add_or_update(0x0800, Some(Arc::new(ResolvableCounter { result: 0 })));
        let event: Arc<dyn CounterEvent> = Arc::new(ResolvableCounter { result: 7 });
        mm.counter_cache()
            .add_or_update(0x1000, Some(Arc::clone(&event)));
        mm.queue_counter_writeback(0x1000, event, 0);

        let addr = GpuVa {
            high: 0,
            low: 0x1000,
        };
        // Without the write-back the read would see the stale 0 -> False.
        assert_eq!(
            get_render_enable(&mm, addr, Condition::ResultNonZero),
            ConditionalRenderEnabled::True,
        );
        // The resolved value is now in guest memory.
        assert_eq!(unsafe { mm.read_val::<u64>(0x1000, true) }, 7);
    }

    const PENDING: u64 = u64::MAX;

    /// A counter event that is in flight until it is flushed, or until its result
    /// was asked for `polls_until_done` times.
    struct PendingCounter {
        result: u64,
        polls_until_done: AtomicU64,
        flushes: AtomicU64,
    }

    impl PendingCounter {
        fn new(result: u64, polls_until_done: u64) -> std::sync::Arc<Self> {
            std::sync::Arc::new(Self {
                result,
                polls_until_done: AtomicU64::new(polls_until_done),
                flushes: AtomicU64::new(0),
            })
        }

        fn flushes(&self) -> u64 {
            self.flushes.load(Ordering::Relaxed)
        }
    }

    impl CounterEvent for PendingCounter {
        fn invalid(&self) -> bool {
            false
        }
        fn set_invalid(&self, _: bool) {}
        fn reserve_for_host_access(&self) -> bool {
            false
        }
        fn flush(&self) {
            self.flushes.fetch_add(1, Ordering::Relaxed);
            self.polls_until_done.store(0, Ordering::Relaxed);
        }
        fn poll_result(&self) -> Option<u64> {
            match self.polls_until_done.load(Ordering::Relaxed) {
                0 => return Some(self.result),
                PENDING => {}
                polls => self.polls_until_done.store(polls - 1, Ordering::Relaxed),
            }
            None
        }
    }

    /// Makes `counters` the pending counters at 0x1000, 0x1010 and so on.
    fn add_pending(mm: &MemoryManager, counters: &[&std::sync::Arc<PendingCounter>]) {
        use std::sync::Arc;

        // See `result_non_zero_reads_the_written_back_counter_value`.
        mm.counter_cache()
            .add_or_update(0x0800, Some(Arc::new(ResolvableCounter { result: 0 })));
        for (gpu_va, &counter) in (0x1000u64..).step_by(16).zip(counters) {
            let event: Arc<dyn CounterEvent> = counter.clone();
            mm.counter_cache()
                .add_or_update(gpu_va, Some(Arc::clone(&event)));
            mm.queue_counter_writeback(gpu_va, event, 0);
        }
    }

    /// Evaluates `condition` with a pipeline that has no host conditional
    /// rendering, and returns which counters were written.
    fn evaluate_recorded(
        mm: &MemoryManager,
        condition: Condition,
    ) -> (ConditionalRenderEnabled, Vec<u64>) {
        let addr = GpuVa {
            high: 0,
            low: 0x1000,
        };
        let mut written = Vec::new();
        let enabled = get_render_enable_with_pipeline(
            &crate::null_renderer::NullPipeline,
            mm,
            addr,
            condition,
            &mut |gpu_va| written.push(gpu_va),
        );
        (enabled, written)
    }

    #[test]
    fn waiting_for_a_counter_reports_what_it_wrote() {
        let mm = make_mm_with_counter(0, 0x1000);
        let counter = PendingCounter::new(7, PENDING);
        add_pending(&mm, &[&counter]);

        let (enabled, written) = evaluate_recorded(&mm, Condition::ResultNonZero);
        assert_eq!(enabled, ConditionalRenderEnabled::True);
        assert_eq!(written, [0x1000]);
        assert_eq!(counter.flushes(), 1);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1000, true) }, 7);

        // The result is known now, and nothing is left to write.
        let (enabled, written) = evaluate_recorded(&mm, Condition::ResultNonZero);
        assert_eq!(enabled, ConditionalRenderEnabled::True);
        assert_eq!(written, []);
        assert_eq!(counter.flushes(), 1);
    }

    #[test]
    fn counters_that_finish_during_the_host_attempt_are_not_flushed() {
        let mm = make_mm_with_counter(0, 0x1000);
        let counter = PendingCounter::new(7, 1);
        add_pending(&mm, &[&counter]);
        let (enabled, written) = evaluate_recorded(&mm, Condition::ResultNonZero);
        assert_eq!(enabled, ConditionalRenderEnabled::True);
        assert_eq!(written, [0x1000]);
        assert_eq!(counter.flushes(), 0);

        // Only the one that is still in flight is waited for.
        let mm = make_mm_with_counter(0, 0x1000);
        let (finished, pending) = (PendingCounter::new(5, 1), PendingCounter::new(5, PENDING));
        add_pending(&mm, &[&finished, &pending]);
        let (enabled, written) = evaluate_recorded(&mm, Condition::Equal);
        assert_eq!(enabled, ConditionalRenderEnabled::True);
        assert_eq!(written, [0x1000, 0x1010]);
        assert_eq!((finished.flushes(), pending.flushes()), (0, 1));
        assert_eq!(
            evaluate_recorded(&mm, Condition::NotEqual),
            (ConditionalRenderEnabled::False, vec![])
        );
    }

    #[test]
    fn comparing_a_counter_with_memory_reports_what_it_wrote() {
        let mm = make_mm_with_counter(0, 0x1000);
        let counter = PendingCounter::new(3, PENDING);
        add_pending(&mm, &[&counter]);

        // Memory at 0x1010 is 0.
        let (enabled, written) = evaluate_recorded(&mm, Condition::NotEqual);
        assert_eq!(enabled, ConditionalRenderEnabled::True);
        assert_eq!(written, [0x1000]);
        assert_eq!(counter.flushes(), 1);
    }

    #[test]
    fn cpu_evaluation_only_flushes_target_addresses() {
        use std::sync::Arc;

        let mm = make_mm_with_counter(0, 0x1000);
        // Queue an unrelated resolved counter at 0x1040 alongside the target at 0x1000.
        mm.counter_cache()
            .add_or_update(0x0800, Some(Arc::new(ResolvableCounter { result: 0 })));
        let target: Arc<dyn CounterEvent> = Arc::new(ResolvableCounter { result: 9 });
        let unrelated: Arc<dyn CounterEvent> = Arc::new(ResolvableCounter { result: 99 });
        mm.counter_cache()
            .add_or_update(0x1000, Some(Arc::clone(&target)));
        mm.queue_counter_writeback(0x1000, target, 0);
        mm.counter_cache()
            .add_or_update(0x1040, Some(Arc::clone(&unrelated)));
        mm.queue_counter_writeback(0x1040, unrelated, 0);

        let (enabled, written) = evaluate_recorded(&mm, Condition::ResultNonZero);
        assert_eq!(enabled, ConditionalRenderEnabled::True);
        assert_eq!(written, [0x1000]);
        assert_eq!(unsafe { mm.read_val::<u64>(0x1000, true) }, 9);
        assert_eq!(
            unsafe { mm.read_val::<u64>(0x1040, true) },
            0,
            "unrelated pending writeback must not be swept on conditional draw"
        );
    }
}
