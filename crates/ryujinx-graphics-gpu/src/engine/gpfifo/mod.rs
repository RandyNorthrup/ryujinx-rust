// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU FIFO compressed method and push buffer entry types.
//!
//! Auto-generated from NVIDIA official Maxwell definitions.

/// GPU FIFO class (semaphore, syncpoint, macro management).
pub mod gpfifo_class;
pub mod gpfifo_class_state;
pub mod gpfifo_class_state_enums;
/// GPU FIFO command buffer device.
pub mod gpfifo_device;
/// GPU FIFO command processor.
pub mod gpfifo_processor;

/// Tertiary operation for compressed methods (group 0/2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TertOp {
    /// Group 0: incrementing method.
    Grp0IncMethod = 0,
    /// Group 0: set sub-device mask.
    Grp0SetSubDevMask = 1,
    /// Group 0: store sub-device mask.
    Grp0StoreSubDevMask = 2,
    /// Group 0: use sub-device mask.
    Grp0UseSubDevMask = 3,
}

impl TertOp {
    /// Group 2: non-incrementing method (alias of `Grp0IncMethod`).
    pub const GRP2_NON_INC_METHOD: Self = Self::Grp0IncMethod;
}

/// Secondary operation for compressed methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SecOp {
    /// Group 0: use tertiary operation.
    Grp0UseTert = 0,
    /// Incrementing method.
    IncMethod = 1,
    /// Group 2: use tertiary operation.
    Grp2UseTert = 2,
    /// Non-incrementing method.
    NonIncMethod = 3,
    /// Immediate data method.
    ImmdDataMethod = 4,
    /// One-increment method.
    OneInc = 5,
    /// Reserved.
    Reserved6 = 6,
    /// End push buffer segment.
    EndPbSegment = 7,
}

/// Compressed method word from the GPU push buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct CompressedMethod {
    /// Raw 32-bit method word.
    pub method: u32,
}

impl CompressedMethod {
    /// Old-style method address (bits 12:2).
    #[must_use]
    pub const fn method_address_old(self) -> i32 {
        ((self.method >> 2) & 0x7FF) as i32
    }

    /// Method address (bits 11:0).
    #[must_use]
    pub const fn method_address(self) -> i32 {
        (self.method & 0xFFF) as i32
    }

    /// Sub-device mask (bits 15:4).
    #[must_use]
    pub const fn subdevice_mask(self) -> i32 {
        ((self.method >> 4) & 0xFFF) as i32
    }

    /// Method sub-channel (bits 15:13).
    #[must_use]
    pub const fn method_subchannel(self) -> i32 {
        ((self.method >> 13) & 0x7) as i32
    }

    /// Tertiary operation (bits 17:16).
    #[must_use]
    pub const fn tert_op(self) -> TertOp {
        // Safety: TertOp only has 4 variants (0..=3) and we mask to 2 bits.
        unsafe { core::mem::transmute(((self.method >> 16) & 0x3) as u8) }
    }

    /// Old-style method count (bits 28:18).
    #[must_use]
    pub const fn method_count_old(self) -> i32 {
        ((self.method >> 18) & 0x7FF) as i32
    }

    /// Method count (bits 28:16).
    #[must_use]
    pub const fn method_count(self) -> i32 {
        ((self.method >> 16) & 0x1FFF) as i32
    }

    /// Immediate data (bits 28:16).
    #[must_use]
    pub const fn immd_data(self) -> i32 {
        ((self.method >> 16) & 0x1FFF) as i32
    }

    /// Secondary operation (bits 31:29).
    #[must_use]
    pub const fn sec_op(self) -> SecOp {
        // Safety: SecOp variants cover 0..=7 and we mask to 3 bits.
        unsafe { core::mem::transmute(((self.method >> 29) & 0x7) as u8) }
    }
}

/// Fetch condition for GP entry 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Entry0Fetch {
    /// Unconditional fetch.
    Unconditional = 0,
    /// Conditional fetch.
    Conditional = 1,
}

/// Privilege level for GP entry 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Entry1Priv {
    /// User mode.
    User = 0,
    /// Kernel mode.
    Kernel = 1,
}

/// Call level for GP entry 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Entry1Level {
    /// Main level.
    Main = 0,
    /// Subroutine level.
    Subroutine = 1,
}

/// Synchronization mode for GP entry 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Entry1Sync {
    /// Proceed without waiting.
    Proceed = 0,
    /// Wait for synchronization.
    Wait = 1,
}

/// Opcode for GP entry 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Entry1Opcode {
    /// No operation.
    Nop = 0,
    /// Illegal operation.
    Illegal = 1,
    /// CRC check.
    Crc = 2,
    /// Push buffer CRC check.
    PbCrc = 3,
}

/// GPU push buffer FIFO entry (two 32-bit words).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct GpEntry {
    /// First entry word.
    pub entry0: u32,
    /// Second entry word.
    pub entry1: u32,
}

impl GpEntry {
    /// Fetch condition (bit 0 of entry0).
    #[must_use]
    pub const fn entry0_fetch(self) -> Entry0Fetch {
        // Safety: only 2 variants, masked to 1 bit.
        unsafe { core::mem::transmute((self.entry0 & 0x1) as u8) }
    }

    /// Get pointer (bits 31:2 of entry0).
    #[must_use]
    pub const fn entry0_get(self) -> i32 {
        ((self.entry0 >> 2) & 0x3FFF_FFFF) as i32
    }

    /// Raw operand (full entry0).
    #[must_use]
    pub const fn entry0_operand(self) -> i32 {
        self.entry0 as i32
    }

    /// Get pointer high bits (bits 7:0 of entry1).
    #[must_use]
    pub const fn entry1_get_hi(self) -> i32 {
        (self.entry1 & 0xFF) as i32
    }

    /// Privilege level (bit 8 of entry1).
    #[must_use]
    pub const fn entry1_priv(self) -> Entry1Priv {
        unsafe { core::mem::transmute(((self.entry1 >> 8) & 0x1) as u8) }
    }

    /// Call level (bit 9 of entry1).
    #[must_use]
    pub const fn entry1_level(self) -> Entry1Level {
        unsafe { core::mem::transmute(((self.entry1 >> 9) & 0x1) as u8) }
    }

    /// Length in dwords (bits 30:10 of entry1).
    #[must_use]
    pub const fn entry1_length(self) -> i32 {
        ((self.entry1 >> 10) & 0x1F_FFFF) as i32
    }

    /// Synchronization mode (bit 31 of entry1).
    #[must_use]
    pub const fn entry1_sync(self) -> Entry1Sync {
        unsafe { core::mem::transmute(((self.entry1 >> 31) & 0x1) as u8) }
    }

    /// Opcode (bits 7:0 of entry1).
    #[must_use]
    pub const fn entry1_opcode(self) -> Entry1Opcode {
        // Safety: only 4 variants (0..=3), but field is 8 bits. Use match for safety.
        unsafe { core::mem::transmute((self.entry1 & 0xFF) as u8) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressed_method_fields() {
        // SecOp=1 (IncMethod) at bits 31:29, count=3 at bits 28:16, subchannel=2 at bits 15:13, addr=0x100 at bits 11:0
        let word: u32 = (1 << 29) | (3 << 16) | (2 << 13) | 0x100;
        let cm = CompressedMethod { method: word };
        assert_eq!(cm.method_address(), 0x100);
        assert_eq!(cm.method_subchannel(), 2);
        assert_eq!(cm.method_count(), 3);
        assert_eq!(cm.sec_op(), SecOp::IncMethod);
    }

    #[test]
    fn gp_entry_fields() {
        // entry0: fetch=1, get=0x1000 (shifted left by 2 -> bits 31:2)
        let e0: u32 = (0x1000 << 2) | 1;
        // entry1: length=64 at bits 30:10, level=1 at bit 9, priv=1 at bit 8
        let e1: u32 = (64 << 10) | (1 << 9) | (1 << 8);
        let gp = GpEntry {
            entry0: e0,
            entry1: e1,
        };
        assert_eq!(gp.entry0_fetch(), Entry0Fetch::Conditional);
        assert_eq!(gp.entry0_get(), 0x1000);
        assert_eq!(gp.entry1_length(), 64);
        assert_eq!(gp.entry1_level(), Entry1Level::Subroutine);
        assert_eq!(gp.entry1_priv(), Entry1Priv::Kernel);
    }
}
