// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU General Purpose FIFO class.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.GPFifo.GPFifoClass`.
//!
//! Handles FIFO register writes for semaphore operations, syncpoint
//! operations, MME macro loading and execution, and barrier commands.

use ryujinx_graphics_device::DeviceState;
use ryujinx_graphics_gal::Capabilities;

use crate::engine::gpfifo::gpfifo_class_state::GpFifoClassState;
use crate::engine::gpfifo::gpfifo_class_state_enums::{
    SemaphoredFormat, SemaphoredOperation, SemaphoredReduction, SemaphoredReleaseSize,
    SyncpointbOperation,
};
use crate::engine::mme::{Macro, MacroStartResult};
use crate::memory::MemoryManager;

use ryujinx_graphics_device::IDeviceState;

/// Number of macro slots.
const MACROS_COUNT: usize = 0x80;

/// Size of macro code memory (256 * 256 words).
const MACRO_CODE_SIZE: usize = 256 * 256;

/// Register byte offsets that trigger handler callbacks.
mod offsets {
    /// Semaphore D register (operation/flags).
    pub const SEMAPHORED: i32 = 0x1C;
    /// Set reference register.
    pub const SET_REFERENCE: i32 = 0x50;
    /// Syncpoint B register (operation/index).
    pub const SYNCPOINTB: i32 = 0x74;
    /// Wait-for-idle register.
    pub const WAIT_FOR_IDLE: i32 = 0x110;
    /// Load MME instruction RAM register.
    pub const LOAD_MME_INSTRUCTION_RAM: i32 = 0x118;
    /// Load MME start address RAM register.
    pub const LOAD_MME_START_ADDRESS_RAM: i32 = 0x120;
    /// Set MME shadow RAM control register.
    pub const SET_MME_SHADOW_RAM_CONTROL: i32 = 0x124;
}

/// Action to perform after a syncpoint register write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncpointbAction {
    /// Wait on a syncpoint.
    Wait {
        /// Syncpoint ID.
        id: u32,
        /// Threshold value.
        threshold: u32,
    },
    /// Increment a syncpoint (and refresh textures).
    Increment {
        /// Syncpoint ID.
        id: u32,
    },
    /// No action (unknown operation).
    None,
}

/// Action to perform after a register write to FIFO class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FifoRegisterAction {
    /// Semaphore operation was handled internally.
    Semaphored,
    /// Syncpoint operation needs external dispatch.
    Syncpointb(SyncpointbAction),
    /// Wait-for-idle: caller should barrier and perform deferred draws.
    WaitForIdle,
    /// Set reference: caller should command buffer barrier and host sync.
    SetReference,
    /// Shadow RAM control changed.
    SetMmeShadowRamControl(i32),
    /// No special handler.
    None,
}

/// GPU General Purpose FIFO class.
///
/// Manages FIFO register state, semaphore operations, syncpoints,
/// and MME macro code/addresses.
pub struct GPFifoClass {
    /// Backing register state.
    state: DeviceState<GpFifoClassState>,
    /// Whether a host sync creation is pending after `WaitForIdle`.
    create_sync_pending: bool,
    /// Macro program slots.
    macros: Vec<Macro>,
    /// Macro code memory.
    macro_code: Vec<i32>,
}

impl GPFifoClass {
    /// Creates a new FIFO class instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: DeviceState::new(),
            create_sync_pending: false,
            macros: (0..MACROS_COUNT).map(|_| Macro::new(0)).collect(),
            macro_code: vec![0; MACRO_CODE_SIZE],
        }
    }

    /// Reads a register value.
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        self.state.read(offset)
    }

    /// Writes a register value and processes any associated callback.
    ///
    /// The returned [`FifoRegisterAction`] indicates what the caller
    /// (typically `GPFifoProcessor`) needs to do in response: barrier,
    /// syncpoint wait/increment, etc.
    ///
    /// For semaphore operations, the memory manager and timestamp are
    /// needed to perform reads/writes. Pass `None` for memory if the
    /// caller handles semaphore externally.
    pub fn write(
        &mut self,
        offset: i32,
        data: i32,
        memory: Option<&MemoryManager>,
        timestamp: u64,
    ) -> FifoRegisterAction {
        self.state.write(offset, data);

        match offset {
            offsets::SEMAPHORED => {
                if let Some(mem) = memory {
                    self.semaphored(mem, timestamp);
                }
                FifoRegisterAction::Semaphored
            }
            offsets::SYNCPOINTB => FifoRegisterAction::Syncpointb(self.decode_syncpointb()),
            offsets::WAIT_FOR_IDLE => {
                self.create_sync_pending = true;
                FifoRegisterAction::WaitForIdle
            }
            offsets::SET_REFERENCE => FifoRegisterAction::SetReference,
            offsets::LOAD_MME_INSTRUCTION_RAM => {
                self.load_mme_instruction_ram(data);
                FifoRegisterAction::None
            }
            offsets::LOAD_MME_START_ADDRESS_RAM => {
                self.load_mme_start_address_ram(data);
                FifoRegisterAction::None
            }
            offsets::SET_MME_SHADOW_RAM_CONTROL => FifoRegisterAction::SetMmeShadowRamControl(data),
            _ => FifoRegisterAction::None,
        }
    }

    /// Returns whether a host sync creation is pending.
    #[must_use]
    pub const fn is_sync_pending(&self) -> bool {
        self.create_sync_pending
    }

    /// Creates any pending syncs from `WaitForIdle`. Returns `true` if
    /// a sync was pending (and the caller should call `create_host_sync_if_needed`).
    pub const fn create_pending_syncs(&mut self) -> bool {
        if self.create_sync_pending {
            self.create_sync_pending = false;
            true
        } else {
            false
        }
    }

    /// Returns a reference to the macro code array.
    #[must_use]
    pub fn macro_code(&self) -> &[i32] {
        &self.macro_code
    }

    // ---------------------------------------------------------------
    // Semaphore
    // ---------------------------------------------------------------

    /// Computes the 40-bit GPU virtual address for the semaphore.
    fn semaphore_address(&self) -> u64 {
        let upper = u64::from(self.state.state().semaphore_a & 0xFF);
        let lower = u64::from(self.state.state().semaphore_b & 0xFFFF_FFFC);
        (upper << 32) | lower
    }

    /// Extracts the semaphore operation from the Semaphored register.
    const fn semaphored_operation(&self) -> Option<SemaphoredOperation> {
        match self.state.state().semaphore_d & 0x1F {
            1 => Some(SemaphoredOperation::Acquire),
            2 => Some(SemaphoredOperation::Release),
            4 => Some(SemaphoredOperation::AcqGeq),
            8 => Some(SemaphoredOperation::AcqAnd),
            16 => Some(SemaphoredOperation::Reduction),
            _ => None,
        }
    }

    /// Extracts the semaphore release size from the Semaphored register.
    const fn semaphored_release_size(&self) -> SemaphoredReleaseSize {
        if (self.state.state().semaphore_d >> 24) & 1 == 0 {
            SemaphoredReleaseSize::SixteenBytes
        } else {
            SemaphoredReleaseSize::FourBytes
        }
    }

    /// Extracts the semaphore reduction operation from the Semaphored register.
    const fn semaphored_reduction(&self) -> SemaphoredReduction {
        match (self.state.state().semaphore_d >> 27) & 0xF {
            0 => SemaphoredReduction::Min,
            1 => SemaphoredReduction::Max,
            2 => SemaphoredReduction::Xor,
            3 => SemaphoredReduction::And,
            4 => SemaphoredReduction::Or,
            5 => SemaphoredReduction::Add,
            6 => SemaphoredReduction::Inc,
            7 => SemaphoredReduction::Dec,
            _ => SemaphoredReduction::Min,
        }
    }

    /// Extracts the semaphore format from the Semaphored register.
    const fn semaphored_format(&self) -> SemaphoredFormat {
        if (self.state.state().semaphore_d >> 31) & 1 == 0 {
            SemaphoredFormat::Signed
        } else {
            SemaphoredFormat::Unsigned
        }
    }

    /// Processes a semaphore operation using the current register state.
    fn semaphored(&self, memory: &MemoryManager, timestamp: u64) {
        let address = self.semaphore_address();
        let mut value = self.state.state().semaphore_c as i32;
        let operation = self.semaphored_operation();
        let is_sixteen_bytes =
            self.semaphored_release_size() == SemaphoredReleaseSize::SixteenBytes;

        match operation {
            Some(SemaphoredOperation::Release) => {
                // SAFETY: Writing payload (and optional 16-byte timestamp) to GPU-mapped memory.
                unsafe {
                    if is_sixteen_bytes {
                        memory.write_val(address + 4, 0i32);
                        memory.write_val(address + 8, timestamp);
                    }
                    memory.write_val(address, value);
                }
            }
            Some(SemaphoredOperation::Reduction) => {
                let signed = self.semaphored_format() == SemaphoredFormat::Signed;
                // SAFETY: Reading the current semaphore value from GPU-mapped memory.
                let mem: i32 = unsafe { memory.read_val(address, false) };

                match self.semaphored_reduction() {
                    SemaphoredReduction::Min => {
                        value = if signed {
                            mem.min(value)
                        } else {
                            (mem as u32).min(value as u32) as i32
                        };
                    }
                    SemaphoredReduction::Max => {
                        value = if signed {
                            mem.max(value)
                        } else {
                            (mem as u32).max(value as u32) as i32
                        };
                    }
                    SemaphoredReduction::Xor => value ^= mem,
                    SemaphoredReduction::And => value &= mem,
                    SemaphoredReduction::Or => value |= mem,
                    SemaphoredReduction::Add => value = value.wrapping_add(mem),
                    SemaphoredReduction::Inc => {
                        value = if (mem as u32) < (value as u32) {
                            mem + 1
                        } else {
                            0
                        };
                    }
                    SemaphoredReduction::Dec => {
                        value = if (mem as u32) > 0 && (mem as u32) <= (value as u32) {
                            mem - 1
                        } else {
                            value
                        };
                    }
                }

                // SAFETY: Writing reduced value (and optional 16-byte timestamp) to GPU-mapped memory.
                unsafe {
                    if is_sixteen_bytes {
                        memory.write_val(address + 4, 0i32);
                        memory.write_val(address + 8, timestamp);
                    }
                    memory.write_val(address, value);
                }
            }
            Some(
                op @ (SemaphoredOperation::Acquire
                | SemaphoredOperation::AcqGeq
                | SemaphoredOperation::AcqAnd),
            ) => {
                // Bounded wait for CPU/cross-channel semaphore release without
                // clobbering guest memory.
                let signed = self.semaphored_format() == SemaphoredFormat::Signed;
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
                while memory.is_mapped(address) {
                    // SAFETY: Reading 32-bit semaphore word from GPU-mapped memory.
                    let mem: i32 = unsafe { memory.read_val(address, false) };
                    let satisfied = match op {
                        SemaphoredOperation::Acquire => mem == value,
                        SemaphoredOperation::AcqGeq => {
                            if signed {
                                mem.wrapping_sub(value) >= 0
                            } else {
                                (mem as u32) >= (value as u32)
                            }
                        }
                        SemaphoredOperation::AcqAnd => (mem & value) != 0,
                        _ => true,
                    };
                    if satisfied || std::time::Instant::now() >= deadline {
                        break;
                    }
                    std::thread::yield_now();
                }
            }
            None => {}
        }
    }

    // ---------------------------------------------------------------
    // Syncpoint
    // ---------------------------------------------------------------

    /// Extracts the syncpoint operation from the Syncpointb register.
    const fn syncpointb_operation(&self) -> SyncpointbOperation {
        if self.state.state().syncpoint_b & 1 == 0 {
            SyncpointbOperation::Wait
        } else {
            SyncpointbOperation::Incr
        }
    }

    /// Extracts the syncpoint index from the Syncpointb register.
    const fn syncpointb_syncpt_index(&self) -> u32 {
        (self.state.state().syncpoint_b >> 8) & 0xFFF
    }

    /// Decodes the syncpoint register into an action.
    const fn decode_syncpointb(&self) -> SyncpointbAction {
        let operation = self.syncpointb_operation();
        let syncpt_id = self.syncpointb_syncpt_index();

        match operation {
            SyncpointbOperation::Wait => SyncpointbAction::Wait {
                id: syncpt_id,
                threshold: self.state.state().syncpoint_a,
            },
            SyncpointbOperation::Incr => SyncpointbAction::Increment { id: syncpt_id },
        }
    }

    // ---------------------------------------------------------------
    // MME Macro Management
    // ---------------------------------------------------------------

    /// Loads a word into the macro instruction RAM at the current pointer,
    /// then auto-increments the pointer.
    fn load_mme_instruction_ram(&mut self, data: i32) {
        let ptr = self.state.state().load_mme_instruction_ram_pointer as usize;
        if ptr < self.macro_code.len() {
            self.macro_code[ptr] = data;
        }
        let next = self
            .state
            .state()
            .load_mme_instruction_ram_pointer
            .wrapping_add(1);
        self.state.state_mut().load_mme_instruction_ram_pointer = next;
    }

    /// Stores a macro start address at the current pointer,
    /// then auto-increments the pointer.
    fn load_mme_start_address_ram(&mut self, argument: i32) {
        let ptr = self.state.state().load_mme_start_address_ram_pointer as usize;
        if ptr < self.macros.len() {
            self.macros[ptr] = Macro::new(argument);
        }
        let next = self
            .state
            .state()
            .load_mme_start_address_ram_pointer
            .wrapping_add(1);
        self.state.state_mut().load_mme_start_address_ram_pointer = next;
    }

    /// Pushes an argument to a macro's execution engine FIFO.
    pub fn mme_push_argument(&mut self, index: usize, gpu_va: u64, argument: i32) {
        if let Some(m) = self.macros.get_mut(index) {
            m.push_argument(gpu_va, argument);
        }
    }

    /// Prepares a macro for execution.
    pub fn mme_start(
        &mut self,
        index: usize,
        capabilities: &Capabilities,
        enable_macro_hle: bool,
        argument: i32,
    ) -> MacroStartResult {
        if let Some(m) = self.macros.get_mut(index) {
            m.start_execution(capabilities, enable_macro_hle, &self.macro_code, argument)
        } else {
            MacroStartResult::None
        }
    }

    /// Executes a pending macro via the MME interpreter.
    pub fn call_mme(&mut self, index: usize, state: &mut dyn IDeviceState) {
        if let Some(m) = self.macros.get_mut(index) {
            m.execute(&self.macro_code, state);
        }
    }

    /// If slot `index` has a pending matched HLE macro, consumes its pending
    /// execution state and returns `(function, arg0, fifo)`.
    pub fn take_pending_hle(
        &mut self,
        index: usize,
    ) -> Option<(
        crate::engine::mme::MacroHleFunctionName,
        i32,
        std::collections::VecDeque<crate::engine::mme::FifoWord>,
    )> {
        self.macros.get_mut(index)?.take_pending_hle()
    }

    /// A macro slot's start position and the first `words` code words at it
    /// (bring-up diagnostics: shows whether macro RAM holds sane code).
    #[must_use]
    pub fn macro_snapshot(&self, index: usize, words: usize) -> Option<(usize, Vec<i32>)> {
        let position = self.macros.get(index)?.position();
        let end = (position + words).min(self.macro_code.len());
        Some((position, self.macro_code.get(position..end)?.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::PteKind;
    use crate::memory::memory_manager::PhysicalMemoryOps;
    use parking_lot::Mutex;

    /// Physical memory mock with actual backing storage.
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
            let start = pa as usize;
            let end = start + data.len();
            if end <= mem.len() {
                data.copy_from_slice(&mem[start..end]);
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
            let start = pa as usize;
            let end = start + data.len();
            if end <= mem.len() {
                mem[start..end].copy_from_slice(data);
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

    /// Creates a `MemoryManager` with backing storage and an identity mapping.
    fn make_test_memory() -> MemoryManager {
        let phys = Box::new(TestPhysicalMem::new(0x10000));
        let mm = MemoryManager::new(phys);
        // Map GPU VA 0x1000..0x11000 -> PA 0x0000..0x10000
        mm.map(0, 0x1000, 0x10000, PteKind::Pitch);
        mm
    }

    /// Reads an i32 from GPU VA in the test memory.
    fn read_i32(mm: &MemoryManager, va: u64) -> i32 {
        unsafe { mm.read_val::<i32>(va, false) }
    }

    /// Writes an i32 to GPU VA in the test memory.
    fn write_i32(mm: &MemoryManager, va: u64, value: i32) {
        unsafe { mm.write_val::<i32>(va, value) }
    }

    // ---------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------

    #[test]
    fn new_class_has_empty_macros() {
        let cls = GPFifoClass::new();
        assert_eq!(cls.macros.len(), MACROS_COUNT);
        assert_eq!(cls.macro_code.len(), MACRO_CODE_SIZE);
        assert!(!cls.is_sync_pending());
    }

    // ---------------------------------------------------------------
    // Bitfield accessors
    // ---------------------------------------------------------------

    #[test]
    fn semaphore_address_extraction() {
        let mut cls = GPFifoClass::new();
        // Semaphore A at offset 0x10: upper 8 bits of address
        cls.state.write(0x10, 0x42);
        // Semaphore B at offset 0x14: lower bits (4-byte aligned)
        cls.state.write(0x14, 0x1000_i32);
        assert_eq!(cls.semaphore_address(), (0x42_u64 << 32) | 0x1000);
    }

    #[test]
    fn semaphored_operation_extraction() {
        let mut cls = GPFifoClass::new();
        // Semaphored at offset 0x1C
        cls.state.write(0x1C, SemaphoredOperation::Release as i32);
        assert_eq!(
            cls.semaphored_operation(),
            Some(SemaphoredOperation::Release)
        );

        cls.state.write(0x1C, SemaphoredOperation::Reduction as i32);
        assert_eq!(
            cls.semaphored_operation(),
            Some(SemaphoredOperation::Reduction)
        );
    }

    #[test]
    fn semaphored_release_size_extraction() {
        let mut cls = GPFifoClass::new();
        // bit[24] = 0 => SixteenBytes
        cls.state.write(0x1C, 0);
        assert_eq!(
            cls.semaphored_release_size(),
            SemaphoredReleaseSize::SixteenBytes
        );
        // bit[24] = 1 => FourBytes
        cls.state.write(0x1C, 1 << 24);
        assert_eq!(
            cls.semaphored_release_size(),
            SemaphoredReleaseSize::FourBytes
        );
    }

    #[test]
    fn semaphored_reduction_extraction() {
        let mut cls = GPFifoClass::new();
        // bits[30:27] = 5 => Add
        cls.state.write(0x1C, 5 << 27);
        assert_eq!(cls.semaphored_reduction(), SemaphoredReduction::Add);
    }

    #[test]
    fn syncpointb_extraction() {
        let mut cls = GPFifoClass::new();
        // Syncpoint A (payload) at 0x70
        cls.state.write(0x70, 100);
        // Syncpoint B at 0x74: bit[0]=1 (Incr), bits[19:8]=42 (syncpt_index)
        cls.state.write(0x74, 1 | (42 << 8));
        assert_eq!(cls.syncpointb_operation(), SyncpointbOperation::Incr);
        assert_eq!(cls.syncpointb_syncpt_index(), 42);
    }

    // ---------------------------------------------------------------
    // Semaphore operations
    // ---------------------------------------------------------------

    #[test]
    fn semaphore_release_writes_payload() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        // Set semaphore address = 0x2000 (mapped via 0x1000 base)
        cls.state.write(0x10, 0); // upper = 0
        cls.state.write(0x14, 0x2000_i32); // lower = 0x2000

        // Set payload = 0xDEAD
        cls.state.write(0x18, 0xDEAD_i32);

        // Set operation = Release (2), release_size = FourBytes (bit 24)
        cls.state.write(0x1C, 2 | (1 << 24));

        cls.semaphored(&mm, 0);

        assert_eq!(read_i32(&mm, 0x2000), 0xDEAD);
    }

    #[test]
    fn semaphore_release_sixteen_bytes_writes_timestamp() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 42);
        // Release (2), SixteenBytes (bit 24 = 0)
        cls.state.write(0x1C, 2);

        cls.semaphored(&mm, 0x1234_5678_9ABC_DEF0);

        // Payload at address
        assert_eq!(read_i32(&mm, 0x2000), 42);
        // Zero at address + 4
        assert_eq!(read_i32(&mm, 0x2004), 0);
        // Timestamp at address + 8
        let ts_lo = read_i32(&mm, 0x2008) as u32;
        let ts_hi = read_i32(&mm, 0x200C) as u32;
        let ts = u64::from(ts_lo) | (u64::from(ts_hi) << 32);
        assert_eq!(ts, 0x1234_5678_9ABC_DEF0);
    }

    #[test]
    fn semaphore_reduction_add() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        // Write initial value 10 at 0x2000
        write_i32(&mm, 0x2000, 10);

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 5); // payload = 5
        // Reduction (16), FourBytes (1<<24), Reduction=Add (5<<27)
        cls.state.write(0x1C, 16 | (1 << 24) | (5 << 27));

        cls.semaphored(&mm, 0);

        // 10 + 5 = 15
        assert_eq!(read_i32(&mm, 0x2000), 15);
    }

    #[test]
    fn semaphore_reduction_min_signed() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        write_i32(&mm, 0x2000, 20);

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 5); // payload = 5
        // Reduction (16), FourBytes (1<<24), Reduction=Min (0<<27), Format=Signed (0<<31)
        cls.state.write(0x1C, 16 | (1 << 24));

        cls.semaphored(&mm, 0);

        assert_eq!(read_i32(&mm, 0x2000), 5);
    }

    #[test]
    fn semaphore_reduction_max_unsigned() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        write_i32(&mm, 0x2000, -1); // 0xFFFFFFFF unsigned max

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 5); // payload = 5
        // Reduction (16), FourBytes (1<<24), Reduction=Max (1<<27), Format=Unsigned (1<<31)
        let unsigned_bit: i32 = (1u32 << 31) as i32;
        cls.state
            .write(0x1C, 16 | (1 << 24) | (1 << 27) | unsigned_bit);

        cls.semaphored(&mm, 0);

        // max(0xFFFFFFFF, 5) unsigned = 0xFFFFFFFF
        assert_eq!(read_i32(&mm, 0x2000), -1);
    }

    #[test]
    fn semaphore_reduction_xor() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        write_i32(&mm, 0x2000, 0xFF);

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 0x0F); // payload
        // Reduction (16), FourBytes (1<<24), Reduction=Xor (2<<27)
        cls.state.write(0x1C, 16 | (1 << 24) | (2 << 27));

        cls.semaphored(&mm, 0);

        assert_eq!(read_i32(&mm, 0x2000), 0xFF ^ 0x0F);
    }

    #[test]
    fn semaphore_reduction_inc() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        // mem=3, value=10 => (3 < 10) => result = 3+1 = 4
        write_i32(&mm, 0x2000, 3);

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 10);
        // Reduction (16), FourBytes (1<<24), Reduction=Inc (6<<27)
        cls.state.write(0x1C, 16 | (1 << 24) | (6 << 27));

        cls.semaphored(&mm, 0);

        assert_eq!(read_i32(&mm, 0x2000), 4);
    }

    #[test]
    fn semaphore_reduction_dec() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        // mem=5, value=10 => (5 > 0 && 5 <= 10) => result = 5-1 = 4
        write_i32(&mm, 0x2000, 5);

        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 10);
        // Reduction (16), FourBytes (1<<24), Reduction=Dec (7<<27)
        cls.state.write(0x1C, 16 | (1 << 24) | (7 << 27));

        cls.semaphored(&mm, 0);

        assert_eq!(read_i32(&mm, 0x2000), 4);
    }

    // ---------------------------------------------------------------
    // Syncpoint action
    // ---------------------------------------------------------------

    #[test]
    fn syncpointb_wait_action() {
        let mut cls = GPFifoClass::new();
        cls.state.write(0x70, 500); // payload (threshold)
        cls.state.write(0x74, 7 << 8); // Wait, syncpt_index=7

        let action = cls.decode_syncpointb();
        assert_eq!(
            action,
            SyncpointbAction::Wait {
                id: 7,
                threshold: 500
            }
        );
    }

    #[test]
    fn syncpointb_increment_action() {
        let mut cls = GPFifoClass::new();
        cls.state.write(0x74, 1 | (3 << 8)); // Incr, syncpt_index=3

        let action = cls.decode_syncpointb();
        assert_eq!(action, SyncpointbAction::Increment { id: 3 });
    }

    // ---------------------------------------------------------------
    // Write dispatch
    // ---------------------------------------------------------------

    #[test]
    fn write_semaphored_returns_action() {
        let mm = make_test_memory();
        let mut cls = GPFifoClass::new();

        // Set up address + release
        cls.state.write(0x10, 0);
        cls.state.write(0x14, 0x2000_i32);
        cls.state.write(0x18, 99);

        let action = cls.write(0x1C, 2 | (1 << 24), Some(&mm), 0);
        assert_eq!(action, FifoRegisterAction::Semaphored);
        assert_eq!(read_i32(&mm, 0x2000), 99);
    }

    #[test]
    fn write_wait_for_idle_sets_pending() {
        let mut cls = GPFifoClass::new();
        let action = cls.write(0x110, 0, None, 0);
        assert_eq!(action, FifoRegisterAction::WaitForIdle);
        assert!(cls.is_sync_pending());

        // Clear it
        assert!(cls.create_pending_syncs());
        assert!(!cls.is_sync_pending());
    }

    #[test]
    fn write_set_reference_returns_action() {
        let mut cls = GPFifoClass::new();
        let action = cls.write(0x50, 0, None, 0);
        assert_eq!(action, FifoRegisterAction::SetReference);
    }

    #[test]
    fn write_syncpointb_returns_action() {
        let mut cls = GPFifoClass::new();
        cls.state.write(0x70, 200); // threshold
        let action = cls.write(0x74, 5 << 8, None, 0); // Wait, id=5
        assert_eq!(
            action,
            FifoRegisterAction::Syncpointb(SyncpointbAction::Wait {
                id: 5,
                threshold: 200
            })
        );
    }

    #[test]
    fn write_shadow_ram_control_returns_value() {
        let mut cls = GPFifoClass::new();
        let action = cls.write(0x124, 2, None, 0);
        assert_eq!(action, FifoRegisterAction::SetMmeShadowRamControl(2));
    }

    // ---------------------------------------------------------------
    // MME Macro loading
    // ---------------------------------------------------------------

    #[test]
    fn load_mme_instruction_ram_auto_increments() {
        let mut cls = GPFifoClass::new();
        // Set pointer to 0
        cls.state.write(0x114, 0);
        // Load two instructions
        cls.write(0x118, 0x1111, None, 0);
        cls.write(0x118, 0x2222, None, 0);

        assert_eq!(cls.macro_code[0], 0x1111);
        assert_eq!(cls.macro_code[1], 0x2222);
        // Pointer should be at 2
        assert_eq!(cls.state.state().load_mme_instruction_ram_pointer, 2);
    }

    #[test]
    fn load_mme_start_address_ram_creates_macros() {
        let mut cls = GPFifoClass::new();
        // Set pointer to 0
        cls.state.write(0x11C, 0);
        // Load start address = 100 for macro 0
        cls.write(0x120, 100, None, 0);
        // Load start address = 200 for macro 1
        cls.write(0x120, 200, None, 0);

        assert_eq!(cls.macros[0].position(), 100);
        assert_eq!(cls.macros[1].position(), 200);
        assert_eq!(cls.state.state().load_mme_start_address_ram_pointer, 2);
    }

    // ---------------------------------------------------------------
    // MME Macro execution
    // ---------------------------------------------------------------

    #[test]
    fn mme_start_and_call() {
        let mut cls = GPFifoClass::new();

        // Load a simple 3-word program at position 0
        cls.macro_code[0] = 0x0000_0090_i32; // NOP-like
        cls.macro_code[1] = 0x0000_0090_i32;
        cls.macro_code[2] = 0x0000_0090_i32;

        // Set macro 0 to start at position 0
        cls.macros[0] = Macro::new(0);

        let caps = Capabilities::default();
        let result = cls.mme_start(0, &caps, false, 0);
        assert_eq!(result, MacroStartResult::None);

        let mut state = DummyDeviceState;
        cls.call_mme(0, &mut state);
    }

    #[test]
    fn mme_push_argument_after_start() {
        let mut cls = GPFifoClass::new();
        cls.macro_code[0] = 0x0000_0090_i32;
        cls.macro_code[1] = 0x0000_0090_i32;
        cls.macro_code[2] = 0x0000_0090_i32;
        cls.macros[0] = Macro::new(0);

        let caps = Capabilities::default();
        cls.mme_start(0, &caps, false, 0);

        // Push an argument (engine should be created now)
        cls.mme_push_argument(0, 0x100, 42);
    }

    /// Dummy device state for macro execution tests.
    struct DummyDeviceState;

    impl IDeviceState for DummyDeviceState {
        fn read(&self, _offset: i32) -> i32 {
            0
        }
        fn write(&mut self, _offset: i32, _data: i32) {}
    }
}
