// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU channel.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.GpuChannel`.
//!
//! Each channel owns a FIFO processor and holds a reference to the shared
//! FIFO device. The channel acts as the bridge between the processor and
//! the device for GPU command submission.

use std::sync::{Arc, Weak};

use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
use crate::engine::gpfifo::gpfifo_processor::{GPFifoProcessor, ProcessorContext};
use crate::memory::MemoryManager;

use parking_lot::RwLock;

/// GPU channel.
///
/// Owns a FIFO command processor and associated memory manager binding.
/// When the channel is bound to a [`MemoryManager`], commands pushed
/// through the channel will operate on that memory manager's address space.
pub struct GpuChannel {
    /// Shared FIFO device for command queue submission.
    device: Arc<GPFifoDevice>,
    /// FIFO command processor (parses commands + dispatches to engines).
    processor: RwLock<GPFifoProcessor>,
    /// Bound memory manager (set via `bind_memory`).
    memory_manager: RwLock<Option<Arc<MemoryManager>>>,
}

impl GpuChannel {
    /// Creates a new GPU channel.
    pub fn new(device: Arc<GPFifoDevice>) -> Self {
        Self {
            device,
            processor: RwLock::new(GPFifoProcessor::new()),
            memory_manager: RwLock::new(None),
        }
    }

    /// Returns a reference to the FIFO device.
    pub fn device(&self) -> &GPFifoDevice {
        &self.device
    }

    /// Returns a weak handle to the FIFO device, for callbacks that may outlive it.
    #[must_use]
    pub fn weak_device(&self) -> Weak<GPFifoDevice> {
        Arc::downgrade(&self.device)
    }

    /// Returns a reference to the bound memory manager, if any.
    pub fn memory_manager(&self) -> Option<Arc<MemoryManager>> {
        self.memory_manager.read().clone()
    }

    /// Binds a memory manager to the channel.
    ///
    /// All subsequent commands will use this memory manager's address space.
    pub fn bind_memory(&self, memory_manager: Arc<MemoryManager>) {
        *self.memory_manager.write() = Some(memory_manager);
        // TODO: Event subscription and pool reloads when
        // BufferManager/TextureManager are ported.
    }

    /// Unbinds the current memory manager.
    pub fn unbind_memory(&self) {
        *self.memory_manager.write() = None;
    }

    /// Processes a command buffer through this channel's processor.
    pub fn process_command_buffer(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        ctx: &dyn ProcessorContext,
    ) {
        self.processor
            .write()
            .process(base_gpu_va, command_buffer, ctx);
    }

    /// Processes a command buffer with a statically dispatched [`ProcessorContext`].
    pub fn process_command_buffer_typed<C: ProcessorContext + ?Sized>(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        ctx: &C,
    ) {
        self.processor
            .write()
            .process_with(base_gpu_va, command_buffer, ctx);
    }

    /// Cooperatively processes a command buffer, returning `Some(resume_index)`
    /// if the channel blocked on an unsatisfied cross-channel GPU semaphore acquire.
    pub fn process_command_buffer_yieldable<C: ProcessorContext + ?Sized>(
        &self,
        base_gpu_va: u64,
        command_buffer: &[i32],
        ctx: &C,
        force_first_sem: bool,
    ) -> Option<usize> {
        self.processor
            .write()
            .process_yieldable(base_gpu_va, command_buffer, ctx, force_first_sem)
    }

    /// Creates pending syncs from `WaitForIdle`.
    pub fn create_pending_syncs(&self, ctx: &dyn ProcessorContext) {
        self.processor.write().create_pending_syncs(ctx);
    }

    /// Forces all engine state dirty (on channel switch).
    pub fn force_all_dirty(&self, ctx: &dyn ProcessorContext) {
        self.processor.read().force_all_dirty(ctx);
    }

    /// Returns read access to the processor (for inspection).
    pub fn processor(&self) -> parking_lot::RwLockReadGuard<'_, GPFifoProcessor> {
        self.processor.read()
    }

    /// Returns write access to the processor.
    pub fn processor_mut(&self) -> parking_lot::RwLockWriteGuard<'_, GPFifoProcessor> {
        self.processor.write()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gpfifo::gpfifo_class::GPFifoClass;
    use crate::memory::PteKind;
    use crate::memory::memory_manager::PhysicalMemoryOps;
    use crate::synchronization::{HostSyncFlags, SynchronizationManager};
    use parking_lot::Mutex;
    use ryujinx_graphics_gal::Capabilities;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Dummy physical memory.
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

    /// Minimal `ProcessorContext` for channel tests.
    struct MinimalCtx {
        mm: MemoryManager,
        sync: SynchronizationManager,
        caps: Capabilities,
        writes: Mutex<Vec<(i32, i32, i32)>>,
        flush_count: AtomicU32,
    }

    impl MinimalCtx {
        fn new() -> Self {
            let mm = MemoryManager::new(Box::new(DummyPhysicalMem));
            mm.map(0, 0x1000, 0x10000, PteKind::Pitch);
            Self {
                mm,
                sync: SynchronizationManager::new(),
                caps: Capabilities::default(),
                writes: Mutex::new(Vec::new()),
                flush_count: AtomicU32::new(0),
            }
        }
    }

    impl ProcessorContext for MinimalCtx {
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
        fn create_host_sync_if_needed(&self, _flags: HostSyncFlags) {}
        fn advance_sequence(&self) {}
        fn pipeline_barrier(&self) {}
        fn pipeline_command_buffer_barrier(&self) {}
        fn refresh_modified_textures(&self) {}
        fn set_flush_skips(&self, _count: i32) {}
        fn write_subchannel(
            &self,
            subchannel: i32,
            byte_offset: i32,
            argument: i32,
            _fifo_class: &mut GPFifoClass,
        ) {
            self.writes.lock().push((subchannel, byte_offset, argument));
        }
        fn load_inline_data(&self, _subchannel: i32, _data: &[i32]) {}
        fn constant_buffer_update(&self, _data: &[i32]) {}
        fn flush_ubo_dirty(&self) {
            self.flush_count.fetch_add(1, Ordering::SeqCst);
        }
        fn perform_deferred_draws(&self) {}
        fn set_shadow_ram_control(&self, _control: i32) {}
        fn force_all_dirty(&self) {}
        fn execute_macro(
            &self,
            _subchannel: i32,
            _macro_index: usize,
            _fifo_class: &mut GPFifoClass,
        ) {
        }
    }

    /// Build an `IncMethod` compressed word.
    fn inc_method(subchannel: i32, method_addr: i32, count: i32) -> i32 {
        let sec_op = 1u32; // IncMethod
        let word = (method_addr as u32 & 0xFFF)
            | ((subchannel as u32 & 0x7) << 13)
            | ((count as u32 & 0x1FFF) << 16)
            | (sec_op << 29);
        word as i32
    }

    #[test]
    fn channel_creation_and_bind() {
        let dev = Arc::new(GPFifoDevice::new());
        let ch = GpuChannel::new(dev);

        assert!(ch.memory_manager().is_none());

        let mm = Arc::new(MemoryManager::new(Box::new(DummyPhysicalMem)));
        ch.bind_memory(mm);
        assert!(ch.memory_manager().is_some());

        ch.unbind_memory();
        assert!(ch.memory_manager().is_none());
    }

    #[test]
    fn channel_processes_commands() {
        let dev = Arc::new(GPFifoDevice::new());
        let ch = GpuChannel::new(dev);
        let ctx = MinimalCtx::new();

        // IncMethod: subchannel=0, method=0x100, count=1
        let commands = vec![inc_method(0, 0x100, 1), 42];

        ch.process_command_buffer(0, &commands, &ctx);

        let writes = ctx.writes.lock();
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0], (0, 0x100 * 4, 42));

        assert_eq!(ctx.flush_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn channel_force_all_dirty() {
        let dev = Arc::new(GPFifoDevice::new());
        let ch = GpuChannel::new(dev);
        let ctx = MinimalCtx::new();
        // Should not panic
        ch.force_all_dirty(&ctx);
    }
}
