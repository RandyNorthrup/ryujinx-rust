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
#[must_use]
pub fn get_render_enable_with_pipeline<P: Pipeline>(
    pipeline: &P,
    memory_manager: &MemoryManager,
    address: GpuVa,
    condition: Condition,
) -> ConditionalRenderEnabled {
    match condition {
        Condition::Always => ConditionalRenderEnabled::True,
        Condition::Never => ConditionalRenderEnabled::False,
        Condition::ResultNonZero => {
            counter_non_zero(Some(pipeline), memory_manager, address.pack())
        }
        Condition::Equal => counter_compare(Some(pipeline), memory_manager, address.pack(), true),
        Condition::NotEqual => {
            counter_compare(Some(pipeline), memory_manager, address.pack(), false)
        }
    }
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
    match condition {
        Condition::Always => ConditionalRenderEnabled::True,
        Condition::Never => ConditionalRenderEnabled::False,
        Condition::ResultNonZero => counter_non_zero::<crate::null_renderer::NullPipeline>(
            None,
            memory_manager,
            address.pack(),
        ),
        Condition::Equal => counter_compare::<crate::null_renderer::NullPipeline>(
            None,
            memory_manager,
            address.pack(),
            true,
        ),
        Condition::NotEqual => counter_compare::<crate::null_renderer::NullPipeline>(
            None,
            memory_manager,
            address.pack(),
            false,
        ),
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
) -> ConditionalRenderEnabled {
    if let Some(evt) = memory_manager.counter_cache().find_event(gpu_va) {
        if let Some(val) = evt.poll_result() {
            memory_manager.flush_counter_writebacks();
            return if val != 0 {
                ConditionalRenderEnabled::True
            } else {
                ConditionalRenderEnabled::False
            };
        }
        if let Some(p) = pipeline {
            if p.try_host_conditional_rendering_dyn_value(evt.as_ref(), 0, false) {
                return ConditionalRenderEnabled::Host;
            }
        }
        evt.flush();
        memory_manager.flush_counter_writebacks();
    }
    if !memory_manager.is_mapped(gpu_va) {
        return ConditionalRenderEnabled::False;
    }
    let value: u64 = unsafe { memory_manager.read_val(gpu_va, true) };
    if value != 0 {
        ConditionalRenderEnabled::True
    } else {
        ConditionalRenderEnabled::False
    }
}

/// Compares two counter values at `gpu_va` and `gpu_va + 16`.
fn counter_compare<P: Pipeline>(
    pipeline: Option<&P>,
    memory_manager: &MemoryManager,
    gpu_va: u64,
    is_equal: bool,
) -> ConditionalRenderEnabled {
    let evt = find_event(memory_manager, gpu_va);
    let evt2 = find_event(memory_manager, gpu_va + 16);

    // Zero-stall fast path: both operands already known without flushing GPU.
    match (&evt, &evt2) {
        (Some(e1), Some(e2)) => {
            if let (Some(x), Some(y)) = (e1.poll_result(), e2.poll_result()) {
                memory_manager.flush_counter_writebacks();
                return if if is_equal { x == y } else { x != y } {
                    ConditionalRenderEnabled::True
                } else {
                    ConditionalRenderEnabled::False
                };
            }
            if let Some(p) = pipeline {
                if p.try_host_conditional_rendering_dyn_event(e1.as_ref(), e2.as_ref(), is_equal) {
                    return ConditionalRenderEnabled::Host;
                }
            }
        }
        (Some(e1), None) => {
            memory_manager.flush_counter_writebacks();
            let y: u64 = unsafe { memory_manager.read_val(gpu_va + 16, true) };
            if let Some(x) = e1.poll_result() {
                return if if is_equal { x == y } else { x != y } {
                    ConditionalRenderEnabled::True
                } else {
                    ConditionalRenderEnabled::False
                };
            }
            if let Some(p) = pipeline {
                if p.try_host_conditional_rendering_dyn_value(e1.as_ref(), y, is_equal) {
                    return ConditionalRenderEnabled::Host;
                }
            }
        }
        (None, Some(e2)) => {
            memory_manager.flush_counter_writebacks();
            let x: u64 = unsafe { memory_manager.read_val(gpu_va, true) };
            if let Some(y) = e2.poll_result() {
                return if if is_equal { x == y } else { x != y } {
                    ConditionalRenderEnabled::True
                } else {
                    ConditionalRenderEnabled::False
                };
            }
            if let Some(p) = pipeline {
                if p.try_host_conditional_rendering_dyn_value(e2.as_ref(), x, is_equal) {
                    return ConditionalRenderEnabled::Host;
                }
            }
        }
        (None, None) => {
            memory_manager.flush_counter_writebacks();
        }
    }

    let mut flushed = false;
    if let Some(e) = &evt {
        e.flush();
        flushed = true;
    }
    if let Some(e) = &evt2 {
        e.flush();
        flushed = true;
    }
    if flushed {
        memory_manager.flush_counter_writebacks();
    }

    let x: u64 = unsafe { memory_manager.read_val(gpu_va, true) };
    let y: u64 = unsafe { memory_manager.read_val(gpu_va + 16, true) };

    let cond_met = if is_equal { x == y } else { x != y };

    if cond_met {
        ConditionalRenderEnabled::True
    } else {
        ConditionalRenderEnabled::False
    }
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
}
