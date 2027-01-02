// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host1x device -- command stream processor.
//!
//! Processes Host1x command buffers, decoding opcodes and dispatching
//! register writes to the appropriate device engines.

use std::sync::{Arc, Mutex};

use crate::class_id::ClassId;
use crate::devices::Devices;
use crate::host1x_class::Host1xClass;
use crate::opcode::OpCode;
use crate::syncpt_incr_manager::SyncptIncrManager;
use crate::thi_device::ThiDevice;
use ryujinx_graphics_device::{IDeviceState, IDeviceStateWithContext, SynchronizationManager};

/// The Host1x command processor.
///
/// Decodes Host1x command buffers and dispatches register writes to
/// registered engine devices. The Host1x class itself handles
/// syncpoint waits.
pub struct Host1xDevice {
    /// The Host1x synchronization class (always registered).
    pub class: Host1xClass,
    devices: Devices,
    syncpt_incr_mgr: Arc<Mutex<SyncptIncrManager>>,
    // Command decoder state.
    current_class: Option<ClassId>,
    count: i32,
    offset: i32,
    mask: i32,
    incrementing: bool,
}

impl Host1xDevice {
    /// Create a new Host1x device backed by `sync_mgr`.
    pub fn new(sync_mgr: Arc<dyn SynchronizationManager>) -> Self {
        let class = Host1xClass::new(Arc::clone(&sync_mgr));
        let syncpt_incr_mgr = Arc::new(Mutex::new(SyncptIncrManager::new(sync_mgr)));
        Self {
            class,
            devices: Devices::new(),
            syncpt_incr_mgr,
            current_class: None,
            count: 0,
            offset: 0,
            mask: 0,
            incrementing: false,
        }
    }

    /// Register a device engine identified by `class_id`.
    ///
    /// The device is wrapped in a THI (Tegra Host Interface) layer that
    /// handles syncpoint increments and method forwarding.
    pub fn register_device(&mut self, class_id: ClassId, device: impl IDeviceState + 'static) {
        let thi = ThiDevice::new(
            class_id,
            Box::new(device),
            Arc::clone(&self.syncpt_incr_mgr),
        );
        self.devices.register_thi(class_id, thi);
    }

    /// Register a context-aware device engine identified by `class_id` (such as
    /// `ClassId::Nvdec` implementing [`IDeviceStateWithContext`]).
    pub fn register_device_with_context(
        &mut self,
        class_id: ClassId,
        device: impl IDeviceStateWithContext + 'static,
    ) {
        let thi = ThiDevice::new_with_context(
            class_id,
            Box::new(device),
            Arc::clone(&self.syncpt_incr_mgr),
        );
        self.devices.register_thi(class_id, thi);
    }

    /// Creates a new NVDEC decoder context, returning its context ID or `-1`
    /// if no context-aware NVDEC device is registered.
    pub fn create_context(&mut self) -> i64 {
        self.devices
            .get_mut(ClassId::Nvdec)
            .and_then(crate::devices::DeviceEntry::create_context)
            .unwrap_or(-1)
    }

    /// Destroys NVDEC decoder context `id` (no-op for `id < 0`).
    pub fn destroy_context(&mut self, id: i64) {
        if id < 0 {
            return;
        }
        if let Some(entry) = self.devices.get_mut(ClassId::Nvdec) {
            entry.destroy_context(id);
        }
    }

    /// Binds NVDEC decoder context `id` as active (no-op for `id < 0`).
    pub fn bind_context(&mut self, id: i64) {
        if id < 0 {
            return;
        }
        if let Some(entry) = self.devices.get_mut(ClassId::Nvdec) {
            entry.bind_context(id);
        }
    }

    /// Submit a command buffer for processing.
    ///
    /// Each element in `buffer` is a 32-bit Host1x command word. Writes that the
    /// buffer has no data for are dropped. The current class is kept, as guests can
    /// split a submission into several buffers and only set it in the first one.
    pub fn submit(&mut self, buffer: &[i32]) {
        self.submit_with_context(buffer, -1);
    }

    /// Bind `context_id` on NVDEC (when non-negative) and submit `buffer`.
    pub fn submit_with_context(&mut self, buffer: &[i32], context_id: i64) {
        self.bind_context(context_id);
        for &value in buffer {
            self.step(value);
        }
        self.finish_buffer();
    }

    /// Process a single 32-bit Host1x command word from an in-progress command
    /// buffer. Call [`Self::finish_buffer`] once the buffer completes so any
    /// truncated trailing command cannot corrupt the next submission.
    pub fn step_word(&mut self, value: i32) {
        self.step(value);
    }

    /// Drop any incomplete multi-word command left at the end of a command
    /// buffer so the first words of the next buffer are never misread as data.
    pub fn finish_buffer(&mut self) {
        // Otherwise the first commands of the next buffer would be used as data.
        let missing = self.count + self.mask.count_ones() as i32;
        if missing != 0 {
            tracing::warn!("Host1x: command buffer ends with {missing} missing data words");
            self.count = 0;
            self.mask = 0;
        }
    }

    /// Process a single Host1x command word.
    fn step(&mut self, value: i32) {
        // If we have a pending masked write, handle it.
        if self.mask != 0 {
            let lsb = self.mask.trailing_zeros() as i32;
            self.mask &= !(1 << lsb);
            self.device_write(self.offset + lsb, value);
            return;
        }

        // If we have a pending count (Incr/NonIncr), handle it.
        if self.count != 0 {
            self.count -= 1;
            let offset = self.offset;
            if self.incrementing {
                self.offset += 1;
            }
            self.device_write(offset, value);
            return;
        }

        // Decode a new opcode from the top 4 bits.
        let opcode_raw = ((value >> 28) & 0xF) as u8;
        let Some(opcode) = OpCode::from_u8(opcode_raw) else {
            tracing::error!("Host1x: unknown opcode {opcode_raw:#x}");
            return;
        };

        match opcode {
            OpCode::SetClass => {
                self.mask = value & 0x3F;
                let class_raw = ((value >> 6) & 0x3FF) as u32;
                self.offset = (value >> 16) & 0xFFF;
                if let Some(class_id) = ClassId::from_u32(class_raw) {
                    self.current_class = Some(class_id);
                } else {
                    tracing::warn!("Host1x: unknown class ID {class_raw:#x}");
                    self.current_class = None;
                }
            }
            OpCode::Incr => {
                self.count = value & 0xFFFF;
                self.offset = (value >> 16) & 0xFFF;
                self.incrementing = true;
            }
            OpCode::NonIncr => {
                self.count = value & 0xFFFF;
                self.offset = (value >> 16) & 0xFFF;
                self.incrementing = false;
            }
            OpCode::Mask => {
                self.mask = value & 0xFFFF;
                self.offset = (value >> 16) & 0xFFF;
            }
            OpCode::Imm => {
                let imm_data = value & 0xFFF;
                let imm_offset = (value >> 16) & 0xFFF;
                self.device_write(imm_offset, imm_data);
            }
            _ => {
                tracing::error!("Host1x: unhandled opcode {opcode:?}");
            }
        }
    }

    /// Write to the current device at the given register offset.
    fn device_write(&mut self, offset: i32, data: i32) {
        let byte_offset = offset * 4;
        match self.current_class {
            Some(ClassId::Host1x) => {
                self.class.write(byte_offset, data);
            }
            Some(class_id) => {
                if let Some(entry) = self.devices.get_mut(class_id) {
                    entry.write(byte_offset, data);
                }
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::time::Duration;

    struct MockSync;

    impl SynchronizationManager for MockSync {
        fn increment_syncpoint(&self, _id: u32) -> u32 {
            0
        }
        fn get_syncpoint_value(&self, _id: u32) -> u32 {
            0
        }
        fn wait_on_syncpoint(&self, _id: u32, _threshold: u32, _timeout: Duration) -> bool {
            true
        }
    }

    static MOCK_LAST_OFFSET: AtomicI32 = AtomicI32::new(-1);
    static MOCK_LAST_DATA: AtomicI32 = AtomicI32::new(-1);

    struct MockEngine;

    impl IDeviceState for MockEngine {
        fn read(&self, _offset: i32) -> i32 {
            0
        }
        fn write(&mut self, offset: i32, data: i32) {
            MOCK_LAST_OFFSET.store(offset, Ordering::Relaxed);
            MOCK_LAST_DATA.store(data, Ordering::Relaxed);
        }
    }

    fn make_set_class(class_id: u32, offset: u32, mask: u32) -> i32 {
        let opcode = (OpCode::SetClass as u32) << 28;
        (opcode | (offset << 16) | ((class_id & 0x3FF) << 6) | (mask & 0x3F)) as i32
    }

    fn make_imm(offset: u32, data: u32) -> i32 {
        let opcode = (OpCode::Imm as u32) << 28;
        (opcode | (offset << 16) | (data & 0xFFF)) as i32
    }

    fn make_incr(offset: u32, count: u32) -> i32 {
        let opcode = (OpCode::Incr as u32) << 28;
        (opcode | (offset << 16) | (count & 0xFFFF)) as i32
    }

    fn make_non_incr(offset: u32, count: u32) -> i32 {
        let opcode = (OpCode::NonIncr as u32) << 28;
        (opcode | (offset << 16) | (count & 0xFFFF)) as i32
    }

    #[test]
    fn set_class_and_imm_write() {
        let sync = Arc::new(MockSync);
        let mut dev = Host1xDevice::new(sync);

        // Write immediate to Host1x class (register at offset 2).
        dev.submit(&[
            make_set_class(ClassId::Host1x as u32, 0, 0),
            make_imm(2, 0x42),
        ]);
        // Host1x register 2 at byte offset 8 should have 0x42.
        assert_eq!(dev.class.read(8), 0x42);
    }

    #[test]
    fn incr_write_to_registered_device() {
        MOCK_LAST_OFFSET.store(-1, Ordering::Relaxed);
        MOCK_LAST_DATA.store(-1, Ordering::Relaxed);

        let sync = Arc::new(MockSync);
        let mut dev = Host1xDevice::new(sync);
        dev.register_device(ClassId::Nvdec, MockEngine);

        // SetClass to Nvdec, then Incr write 2 values starting at offset 4.
        dev.submit(&[
            make_set_class(ClassId::Nvdec as u32, 0, 0),
            make_incr(4, 2),
            0x100, // Written to offset 4 (byte offset 16) via THI
            0x200, // Written to offset 5 (byte offset 20) via THI
        ]);

        // THI intercepts at its own register offsets, so the actual
        // forwarding depends on THI state. For this test, just verify
        // the command stream was processed without panic.
    }

    #[test]
    fn non_incr_write() {
        let sync = Arc::new(MockSync);
        let mut dev = Host1xDevice::new(sync);
        dev.register_device(ClassId::Vic, MockEngine);

        // NonIncr write: 3 values all to the same register offset.
        dev.submit(&[
            make_set_class(ClassId::Vic as u32, 0, 0),
            make_non_incr(10, 3),
            0xA,
            0xB,
            0xC,
        ]);
        // Should process without panic.
    }

    #[test]
    fn mask_write() {
        let sync = Arc::new(MockSync);
        let mut dev = Host1xDevice::new(sync);

        // SetClass with mask = 0b101 at offset 0 -> writes to offset 0 and 2.
        dev.submit(&[
            make_set_class(ClassId::Host1x as u32, 0, 0b101),
            0x11, // mask bit 0 -> write to offset 0
            0x22, // mask bit 2 -> write to offset 2
        ]);
        assert_eq!(dev.class.read(0), 0x11);
        assert_eq!(dev.class.read(8), 0x22);
    }

    #[test]
    fn thi_method_forwarding_and_deferred_syncpt_increment() {
        use std::sync::atomic::AtomicU32;

        struct CountingSync([AtomicU32; 8]);
        impl SynchronizationManager for CountingSync {
            fn increment_syncpoint(&self, id: u32) -> u32 {
                self.0[id as usize].fetch_add(1, Ordering::Relaxed) + 1
            }
            fn get_syncpoint_value(&self, id: u32) -> u32 {
                self.0[id as usize].load(Ordering::Relaxed)
            }
            fn wait_on_syncpoint(&self, _id: u32, _threshold: u32, _timeout: Duration) -> bool {
                true
            }
        }

        let sync = Arc::new(CountingSync(std::array::from_fn(|_| AtomicU32::new(0))));
        let mut dev = Host1xDevice::new(Arc::clone(&sync) as Arc<dyn SynchronizationManager>);
        dev.register_device(ClassId::Nvdec, MockEngine);
        MOCK_LAST_OFFSET.store(-1, Ordering::Relaxed);
        MOCK_LAST_DATA.store(-1, Ordering::Relaxed);

        // SetClass(Nvdec), write THI Method0 (word 0x10 -> byte 0x40) = 0xC0 (Execute),
        // THI Method1 (word 0x11 -> byte 0x44) = 0x55, then THI IncrSyncpt (word 0)
        // with cond=1 (OP_DONE, deferred) on syncpoint 5 and cond=0 (immediate) on syncpoint 5.
        dev.submit(&[
            make_set_class(ClassId::Nvdec as u32, 0, 0),
            make_incr(0x10, 2),
            0xC0,
            0x55,
            make_imm(0x00, (1 << 8) | 5),
            make_imm(0x00, 5),
        ]);

        assert_eq!(MOCK_LAST_OFFSET.load(Ordering::Relaxed), 0xC0 * 4);
        assert_eq!(MOCK_LAST_DATA.load(Ordering::Relaxed), 0x55);
        assert_eq!(sync.get_syncpoint_value(5), 2);
    }

    #[test]
    fn context_aware_nvdec_forwards_create_bind_and_destroy() {
        use std::sync::atomic::AtomicI64;

        struct MockCtxEngine {
            bound: Arc<AtomicI64>,
            destroyed: Arc<AtomicI64>,
            next_id: i64,
        }
        impl IDeviceState for MockCtxEngine {
            fn read(&self, _offset: i32) -> i32 {
                0
            }
            fn write(&mut self, _offset: i32, _data: i32) {}
        }
        impl IDeviceStateWithContext for MockCtxEngine {
            fn create_context(&mut self) -> i64 {
                let id = self.next_id;
                self.next_id += 1;
                id
            }
            fn destroy_context(&mut self, id: i64) {
                self.destroyed.store(id, Ordering::Relaxed);
            }
            fn bind_context(&mut self, id: i64) {
                self.bound.store(id, Ordering::Relaxed);
            }
        }

        let bound = Arc::new(AtomicI64::new(-1));
        let destroyed = Arc::new(AtomicI64::new(-1));
        let mut dev = Host1xDevice::new(Arc::new(MockSync));
        dev.register_device_with_context(
            ClassId::Nvdec,
            MockCtxEngine {
                bound: Arc::clone(&bound),
                destroyed: Arc::clone(&destroyed),
                next_id: 7,
            },
        );

        let id = dev.create_context();
        assert_eq!(id, 7);
        dev.submit_with_context(&[], id);
        assert_eq!(bound.load(Ordering::Relaxed), 7);
        dev.destroy_context(id);
        assert_eq!(destroyed.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn truncated_buffers_do_not_affect_the_next_one() {
        let set_class = make_set_class(ClassId::Host1x as u32, 0, 0);
        let set_class_with_mask = make_set_class(ClassId::Host1x as u32, 0, 0b111);
        let mask = (OpCode::Mask as i32) << 28 | 0b110;
        for truncated in [
            vec![set_class, make_incr(1, 3), 0x11],
            vec![set_class, make_non_incr(1, 3), 0x11],
            vec![set_class, mask, 0x11],
            vec![set_class_with_mask, 0x10, 0x11],
        ] {
            let mut dev = Host1xDevice::new(Arc::new(MockSync));
            dev.submit(&truncated);
            assert_eq!(dev.class.read(4), 0x11);

            // The class is still set.
            dev.submit(&[make_imm(2, 0x42), make_imm(3, 0x43)]);
            assert_eq!(dev.class.read(4), 0x11);
            assert_eq!(dev.class.read(8), 0x42);
            assert_eq!(dev.class.read(12), 0x43);
        }
    }
}
