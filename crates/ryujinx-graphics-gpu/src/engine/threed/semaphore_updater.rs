// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Semaphore updater -- GPU semaphore/counter reporting to guest memory.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.Threed.SemaphoreUpdater`.
//!
//! The Payload case writes its value immediately. GPU counter cases
//! (`SamplesPassed`/`PrimitivesGenerated`/transform-feedback) report a query on
//! the renderer, store the event in `CounterCache` (for conditional rendering +
//! unmap invalidation), and queue a deferred write-back via
//! [`MemoryManager::queue_counter_writeback`]; the result + timestamp land in
//! guest memory when [`MemoryManager::flush_counter_writebacks`] runs after the
//! renderer resolves its queries. This is the poll equivalent of C#
//! `ReportCounter`'s async `resultHandler` callback.
//!
//! Note: TextureManager.RenderTargetScale is not yet available (`TextureManager`
//! not ported). `SamplesPassed` uses a default scale of 1.0 until wired.

use std::sync::Arc;

use ryujinx_graphics_gal::CounterType;
use ryujinx_graphics_gal::Renderer;

use crate::engine::types::GpuVa;
use crate::gpu_context::GpuContext;
use crate::memory::MemoryManager;
use crate::synchronization::{HostSyncFlags, try_decode_syncpt_shim};

/// Counter type for GPU counter reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[allow(dead_code)]
enum ResetCounterType {
    SamplesPassed = 1,
    ZcullStats = 2,
    TransformFeedbackPrimitivesWritten = 0x10,
    InputVertices = 0x12,
    InputPrimitives = 0x13,
    VertexShaderInvocations = 0x15,
    TessControlShaderInvocations = 0x16,
    TessEvaluationShaderInvocations = 0x17,
    TessEvaluationShaderPrimitives = 0x18,
    GeometryShaderInvocations = 0x1a,
    GeometryShaderPrimitives = 0x1b,
    ClipperInputPrimitives = 0x1c,
    ClipperOutputPrimitives = 0x1d,
    FragmentShaderInvocations = 0x1e,
    PrimitivesGenerated = 0x1f,
}

/// Counter type for GPU counter reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[allow(dead_code)]
enum ReportCounterType {
    Payload = 0,
    InputVertices = 1,
    InputPrimitives = 3,
    VertexShaderInvocations = 5,
    GeometryShaderInvocations = 7,
    GeometryShaderPrimitives = 9,
    ZcullStats0 = 0xa,
    TransformFeedbackPrimitivesWritten = 0xb,
    ZcullStats1 = 0xc,
    ZcullStats2 = 0xe,
    ClipperInputPrimitives = 0xf,
    ZcullStats3 = 0x10,
    ClipperOutputPrimitives = 0x11,
    PrimitivesGenerated = 0x12,
    FragmentShaderInvocations = 0x13,
    SamplesPassed = 0x15,
    TransformFeedbackOffset = 0x1a,
    TessControlShaderInvocations = 0x1b,
    TessEvaluationShaderInvocations = 0x1d,
    TessEvaluationShaderPrimitives = 0x1f,
}

/// Packed GPU counter data (including GPU timestamp) written to memory.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct CounterData {
    /// Counter value.
    pub counter: u64,
    /// GPU timestamp at the time of reporting.
    pub timestamp: u64,
}

/// Resets the value of an internal GPU counter back to zero.
///
/// Caller provides the raw method argument and a reference to the GPU
/// context (which owns the renderer).
pub fn reset_counter<R: Renderer>(context: &GpuContext<R>, argument: i32) {
    let type_val = argument as u32;
    match type_val {
        1 => context.renderer().reset_counter(CounterType::SamplesPassed),
        0x1f => context
            .renderer()
            .reset_counter(CounterType::PrimitivesGenerated),
        0x10 => context
            .renderer()
            .reset_counter(CounterType::TransformFeedbackPrimitivesWritten),
        _ => {}
    }
}

/// Writes a GPU counter or semaphore to guest memory.
///
/// `semaphore_address` and `semaphore_payload` come from the 3D class state.
/// `render_target_scale` should come from `TextureManager` when available;
/// pass 1.0 as fallback.
pub fn report<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    argument: i32,
    semaphore_address: GpuVa,
    semaphore_payload: i32,
    render_target_scale: f32,
) {
    let op = argument & 3;
    let report_type = ((argument >> 23) & 0x1f) as u32;
    // Bit 28: 0 = FourWords (16 bytes with timestamp), 1 = OneWord (4 bytes).
    let four_words = ((argument >> 28) & 1) == 0;

    match op {
        0 => {
            // Release
            release_semaphore(
                context,
                memory_manager,
                semaphore_address,
                semaphore_payload,
                four_words,
            );
        }
        2 => {
            // Counter
            report_counter(
                context,
                memory_manager,
                report_type,
                semaphore_address,
                semaphore_payload,
                render_target_scale,
            );
        }
        3 => {
            // Reduction (bits 12..15 = op, bit 17 = unsigned format).
            let gpu_va = semaphore_address.pack();
            if memory_manager.is_mapped(gpu_va) {
                let red_op = (argument >> 12) & 0x7;
                let unsigned = ((argument >> 17) & 1) != 0;
                // SAFETY: `gpu_va` verified mapped above.
                let mem: i32 = unsafe { memory_manager.read_val(gpu_va, false) };
                let reduced = match red_op {
                    0 => mem.wrapping_add(semaphore_payload),
                    1 => {
                        if unsigned {
                            (mem as u32).min(semaphore_payload as u32) as i32
                        } else {
                            mem.min(semaphore_payload)
                        }
                    }
                    2 => {
                        if unsigned {
                            (mem as u32).max(semaphore_payload as u32) as i32
                        } else {
                            mem.max(semaphore_payload)
                        }
                    }
                    3 => {
                        if (mem as u32) < (semaphore_payload as u32) {
                            mem.wrapping_add(1)
                        } else {
                            0
                        }
                    }
                    4 => {
                        if (mem as u32) > 0 && (mem as u32) <= (semaphore_payload as u32) {
                            mem.wrapping_sub(1)
                        } else {
                            semaphore_payload
                        }
                    }
                    5 => mem & semaphore_payload,
                    6 => mem | semaphore_payload,
                    _ => mem ^ semaphore_payload,
                };
                release_semaphore(
                    context,
                    memory_manager,
                    semaphore_address,
                    reduced,
                    four_words,
                );
            }
        }
        _ => {}
    }
}

/// Writes (releases) a GPU semaphore value (4-byte or 16-byte timestamp struct) to guest memory.
fn release_semaphore<R: Renderer>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    semaphore_address: GpuVa,
    semaphore_payload: i32,
    four_words: bool,
) {
    let gpu_va = semaphore_address.pack();
    if let Some(syncpt_id) = try_decode_syncpt_shim(gpu_va) {
        context.advance_sequence();
        context.create_host_sync_if_needed(HostSyncFlags::STRICT_SYNCPOINT);
        context.renderer().update_counters();
        memory_manager.flush_counter_writebacks();
        context.synchronization().increment_syncpoint(syncpt_id);
        return;
    }
    context.create_host_sync_if_needed(HostSyncFlags::NONE);
    memory_manager.mark_report_page(gpu_va);
    if four_words {
        let counter_data = CounterData {
            counter: u64::from(semaphore_payload as u32),
            timestamp: context.get_timestamp(),
        };
        write_counter_data(memory_manager, gpu_va, counter_data);
    } else {
        let data = semaphore_payload.to_le_bytes();
        memory_manager.write_tracked_resource(gpu_va, &data);
    }
    context.advance_sequence();
}

/// Executes an Ampere `NVC797_REPORT_SEMAPHORE_EXECUTE` (`0x0168`) or
/// `NVC7C0_REPORT_SEMAPHORE_EXECUTE` (`0x0168`) semaphore operation.
#[allow(clippy::too_many_arguments)]
pub fn report_ampere<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    execute_word: i32,
    gpu_va: u64,
    payload_lo: u32,
    payload_hi: u32,
    render_target_scale: f32,
    is_compute: bool,
) {
    let exec = execute_word as u32;
    let op = exec & 0x3;
    let (structure_size, reduction_en, red_op, red_signed, payload64_en, report_type) =
        if is_compute {
            (
                (exec >> 3) & 0x3,
                ((exec >> 6) & 1) != 0,
                (exec >> 7) & 0x7,
                ((exec >> 10) & 0x3) == 1,
                ((exec >> 12) & 1) != 0,
                0u32,
            )
        } else {
            (
                (exec >> 13) & 0x3,
                ((exec >> 20) & 1) != 0,
                (exec >> 21) & 0x7,
                ((exec >> 24) & 0x3) == 1,
                ((exec >> 27) & 1) != 0,
                (exec >> 7) & 0x1F,
            )
        };

    match op {
        // 0 = RELEASE
        0 => {
            if let Some(syncpt_id) = try_decode_syncpt_shim(gpu_va) {
                context.advance_sequence();
                context.create_host_sync_if_needed(HostSyncFlags::STRICT_SYNCPOINT);
                context.renderer().update_counters();
                memory_manager.flush_counter_writebacks();
                context.synchronization().increment_syncpoint(syncpt_id);
                return;
            }
            let payload64 = (u64::from(payload_hi) << 32) | u64::from(payload_lo);
            if reduction_en {
                if memory_manager.is_mapped(gpu_va) {
                    if payload64_en {
                        // SAFETY: Verified mapped 64-bit address.
                        let mem: u64 = unsafe { memory_manager.read_val(gpu_va, false) };
                        let out = match red_op {
                            0 => mem.wrapping_add(payload64),
                            1 => {
                                if red_signed {
                                    (mem as i64).min(payload64 as i64) as u64
                                } else {
                                    mem.min(payload64)
                                }
                            }
                            2 => {
                                if red_signed {
                                    (mem as i64).max(payload64 as i64) as u64
                                } else {
                                    mem.max(payload64)
                                }
                            }
                            3 => {
                                if mem < payload64 {
                                    mem.wrapping_add(1)
                                } else {
                                    0
                                }
                            }
                            4 => {
                                if mem > 0 && mem <= payload64 {
                                    mem.wrapping_sub(1)
                                } else {
                                    payload64
                                }
                            }
                            5 => mem & payload64,
                            6 => mem | payload64,
                            _ => mem ^ payload64,
                        };
                        write_ampere_release(
                            context,
                            memory_manager,
                            gpu_va,
                            out,
                            true,
                            structure_size,
                        );
                    } else {
                        // SAFETY: Verified mapped 32-bit address.
                        let mem: u32 = unsafe { memory_manager.read_val(gpu_va, false) };
                        let out = match red_op {
                            0 => mem.wrapping_add(payload_lo),
                            1 => {
                                if red_signed {
                                    (mem as i32).min(payload_lo as i32) as u32
                                } else {
                                    mem.min(payload_lo)
                                }
                            }
                            2 => {
                                if red_signed {
                                    (mem as i32).max(payload_lo as i32) as u32
                                } else {
                                    mem.max(payload_lo)
                                }
                            }
                            3 => {
                                if mem < payload_lo {
                                    mem.wrapping_add(1)
                                } else {
                                    0
                                }
                            }
                            4 => {
                                if mem > 0 && mem <= payload_lo {
                                    mem.wrapping_sub(1)
                                } else {
                                    payload_lo
                                }
                            }
                            5 => mem & payload_lo,
                            6 => mem | payload_lo,
                            _ => mem ^ payload_lo,
                        };
                        write_ampere_release(
                            context,
                            memory_manager,
                            gpu_va,
                            u64::from(out),
                            false,
                            structure_size,
                        );
                    }
                }
            } else {
                write_ampere_release(
                    context,
                    memory_manager,
                    gpu_va,
                    if payload64_en {
                        payload64
                    } else {
                        u64::from(payload_lo)
                    },
                    payload64_en,
                    structure_size,
                );
            }
        }
        // 2 = REPORT_ONLY
        2 => {
            if let Some(syncpt_id) = try_decode_syncpt_shim(gpu_va) {
                context.advance_sequence();
                context.create_host_sync_if_needed(HostSyncFlags::STRICT_SYNCPOINT);
                context.renderer().update_counters();
                memory_manager.flush_counter_writebacks();
                context.synchronization().increment_syncpoint(syncpt_id);
                return;
            }
            let addr = GpuVa {
                high: (gpu_va >> 32) as u32,
                low: gpu_va as u32,
            };
            report_counter(
                context,
                memory_manager,
                report_type,
                addr,
                payload_lo as i32,
                render_target_scale,
            );
        }
        _ => {}
    }
}

fn write_ampere_release<R: Renderer>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    gpu_va: u64,
    payload: u64,
    payload64: bool,
    structure_size: u32,
) {
    context.create_host_sync_if_needed(HostSyncFlags::NONE);
    memory_manager.mark_report_page(gpu_va);
    match structure_size {
        // 0 = FOUR_WORDS (16 bytes: payload + timestamp)
        0 => {
            let counter_data = CounterData {
                counter: payload,
                timestamp: context.get_timestamp(),
            };
            write_counter_data(memory_manager, gpu_va, counter_data);
        }
        // 2 = TWO_WORDS (8 bytes)
        2 => {
            memory_manager.write_tracked_resource(gpu_va, &payload.to_le_bytes());
        }
        // 1 = ONE_WORD (4 bytes, or 8 bytes if payload64)
        _ => {
            if payload64 {
                memory_manager.write_tracked_resource(gpu_va, &payload.to_le_bytes());
            } else {
                memory_manager.write_tracked_resource(gpu_va, &(payload as u32).to_le_bytes());
            }
        }
    }
    context.advance_sequence();
}

/// Writes a GPU counter to guest memory with a timestamp.
fn report_counter<R: Renderer + 'static>(
    context: &GpuContext<R>,
    memory_manager: &MemoryManager,
    report_type: u32,
    semaphore_address: GpuVa,
    semaphore_payload: i32,
    render_target_scale: f32,
) {
    let gpu_va = semaphore_address.pack();
    memory_manager.mark_report_page(gpu_va);
    let ticks = context.get_timestamp();

    match report_type {
        // Payload -- write immediately, zero-extending 32-bit payload so bit 31
        // does not sign-extend into the upper 32 bits. Clear any prior hardware
        // counter event at `gpu_va` (matching C# `SemaphoreUpdater.ReportCounter`).
        0 => {
            memory_manager.counter_cache().add_or_update(gpu_va, None);
            let counter_data = CounterData {
                counter: u64::from(semaphore_payload as u32),
                timestamp: ticks,
            };
            write_counter_data(memory_manager, gpu_va, counter_data);
        }
        // SamplesPassed
        0x15 => {
            let divisor = render_target_scale * render_target_scale;
            let evt = context
                .renderer()
                .report_counter(CounterType::SamplesPassed, divisor, false);
            register_counter(memory_manager, gpu_va, evt, ticks);
        }
        // PrimitivesGenerated
        0x12 => {
            let evt =
                context
                    .renderer()
                    .report_counter(CounterType::PrimitivesGenerated, 1.0, false);
            register_counter(memory_manager, gpu_va, evt, ticks);
        }
        // TransformFeedbackPrimitivesWritten
        0xb => {
            let evt = context.renderer().report_counter(
                CounterType::TransformFeedbackPrimitivesWritten,
                1.0,
                false,
            );
            register_counter(memory_manager, gpu_va, evt, ticks);
        }
        // All other Maxwell report types (ZcullStats, shader invocations, etc.):
        // clear any prior counter event and write a 0 counter + live GPU timestamp
        // so guest spin-waits never deadlock.
        _ => {
            memory_manager.counter_cache().add_or_update(gpu_va, None);
            let counter_data = CounterData {
                counter: 0,
                timestamp: ticks,
            };
            write_counter_data(memory_manager, gpu_va, counter_data);
        }
    }
}

/// Registers a freshly reported GPU counter: stores it in the counter cache
/// (for conditional rendering + unmap invalidation) and queues its deferred
/// write-back to `gpu_va`. Mirrors C# `SemaphoreUpdater.ReportCounter` adding
/// the event to `CounterCache` and registering its `resultHandler`.
fn register_counter<E: ryujinx_graphics_gal::CounterEvent + 'static>(
    memory_manager: &MemoryManager,
    gpu_va: u64,
    evt: E,
    ticks: u64,
) {
    let event: Arc<dyn ryujinx_graphics_gal::CounterEvent> = Arc::new(evt);
    memory_manager
        .counter_cache()
        .add_or_update(gpu_va, Some(Arc::clone(&event)));
    memory_manager.queue_counter_writeback(gpu_va, event, ticks);
}

/// Writes `CounterData` to GPU virtual address.
fn write_counter_data(memory_manager: &MemoryManager, gpu_va: u64, data: CounterData) {
    let mut bytes = [0u8; 16];
    bytes[0..8].copy_from_slice(&data.counter.to_le_bytes());
    bytes[8..16].copy_from_slice(&data.timestamp.to_le_bytes());
    memory_manager.write_tracked_resource(gpu_va, &bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_data_layout() {
        assert_eq!(std::mem::size_of::<CounterData>(), 16);
        assert_eq!(std::mem::align_of::<CounterData>(), 8);
    }

    #[test]
    fn reset_counter_type_values() {
        assert_eq!(ResetCounterType::SamplesPassed as u32, 1);
        assert_eq!(
            ResetCounterType::TransformFeedbackPrimitivesWritten as u32,
            0x10
        );
        assert_eq!(ResetCounterType::PrimitivesGenerated as u32, 0x1f);
    }

    #[test]
    fn report_counter_type_values() {
        assert_eq!(ReportCounterType::Payload as u32, 0);
        assert_eq!(ReportCounterType::SamplesPassed as u32, 0x15);
        assert_eq!(ReportCounterType::PrimitivesGenerated as u32, 0x12);
        assert_eq!(
            ReportCounterType::TransformFeedbackPrimitivesWritten as u32,
            0xb
        );
        assert_eq!(ReportCounterType::TessControlShaderInvocations as u32, 0x1b);
    }

    #[test]
    fn counter_data_default() {
        let cd = CounterData::default();
        assert_eq!(cd.counter, 0);
        assert_eq!(cd.timestamp, 0);
    }

    #[test]
    fn report_release_writes_payload_to_guest_memory() {
        use crate::engine::test_utils::MockRenderer;
        use crate::gpu_context::GpuContext;
        use crate::graphics_config::GraphicsConfig;
        use crate::memory::memory_manager::PhysicalMemoryOps;
        use crate::memory::{MemoryManager, PteKind};
        use ryujinx_common::configuration::DirtyHacks;
        use std::sync::Mutex;

        // Flat byte-addressed physical memory backing for the test.
        struct TestMem(Mutex<Vec<u8>>);
        impl PhysicalMemoryOps for TestMem {
            fn read(&self, pa: u64, data: &mut [u8]) {
                let m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
                data.copy_from_slice(&m[s..s + data.len()]);
            }
            fn read_tracked(&self, pa: u64, data: &mut [u8]) {
                self.read(pa, data);
            }
            fn get_span(&self, pa: u64, size: usize, _tracked: bool) -> Vec<u8> {
                let mut v = vec![0u8; size];
                self.read(pa, &mut v);
                v
            }
            fn write(&self, pa: u64, data: &[u8]) {
                let mut m = self.0.lock().unwrap();
                let s = usize::try_from(pa).expect("pa fits usize");
                m[s..s + data.len()].copy_from_slice(data);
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

        let context = GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        );
        let mm = MemoryManager::new(Box::new(TestMem(Mutex::new(vec![0u8; 0x1_0000]))));

        // Map one page: GPU VA 0x1000 -> physical 0x2000.
        let va = 0x1000u64;
        mm.map(0x2000, va, 0x1000, PteKind::Pitch);

        // A 3D-class semaphore "Release" (control op == 0) writes `payload` to
        // `va` -- exactly the GPU completion fence a game spin-waits on during
        // init (the module-162 path). Verify the fence reaches guest memory.
        let payload = 0x1234_5678_i32;
        let address = GpuVa {
            high: u32::try_from(va >> 32).expect("high fits"),
            low: u32::try_from(va & 0xFFFF_FFFF).expect("low fits"),
        };
        report(&context, &mm, 0, address, payload, 1.0);

        let stored = mm.get_span(va, 4, false);
        assert_eq!(
            i32::from_le_bytes(stored.try_into().expect("4 bytes")),
            payload,
            "3D-class semaphore Release writes the fence payload to guest memory",
        );
    }
}
