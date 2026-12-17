// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The VIC register file. Port of C# `Ryujinx.Graphics.Vic.VicRegisters`.
//!
//! The guest programs VIC by writing the guest addresses of the config struct,
//! the per-slot source-surface planes, and the output-surface planes, then
//! writes the `Execute` register to run a composite. Address registers hold the
//! guest address shifted right by 8 (256-byte units).

/// Number of 32-bit registers the VIC register file holds.
pub const REGISTER_WORDS: usize = 0x200;

/// The three plane offsets (luma + the two chroma planes) of a surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlaneOffsets {
    /// Guest address of the luma (Y) plane.
    pub luma: u64,
    /// Guest address of the first chroma (U/Cb) plane.
    pub chroma_u: u64,
    /// Guest address of the second chroma (V/Cr) plane.
    pub chroma_v: u64,
}

/// Byte offsets of the VIC registers used here.
mod offset {
    /// `Execute` -- writing it runs a composite.
    pub const EXECUTE: usize = 0x300;
    /// `SetSurfacexSlotx[0][0]` -- the per-(slot, frame) source plane offsets.
    pub const SET_SURFACE_SLOT: usize = 0x400;
    /// `SetConfigStructOffset` -- guest address (>>8) of the config struct.
    pub const SET_CONFIG_STRUCT_OFFSET: usize = 0x708;
    /// `SetOutputSurface` -- the output-surface plane offsets (3 registers).
    pub const SET_OUTPUT_SURFACE: usize = 0x720;
}

/// Slots per surface array and frames per slot (`Array8<Array8<PlaneOffsets>>`).
pub const SLOTS: usize = 8;
/// Frames stored per slot (current / previous / next / ...).
pub const FRAMES_PER_SLOT: usize = 8;
/// Size in bytes of one `PlaneOffsets` register group (3 u32).
const PLANE_OFFSETS_BYTES: usize = 12;

/// Shifts a 256-byte-unit register value into a guest byte address.
const fn extend_offset(value: u32) -> u64 {
    (value as u64) << 8
}

/// The VIC register file: a flat word array addressed by byte offset.
pub struct VicRegisters {
    words: Box<[u32; REGISTER_WORDS]>,
}

impl Default for VicRegisters {
    fn default() -> Self {
        Self::new()
    }
}

impl VicRegisters {
    /// Creates a zeroed register file.
    #[must_use]
    pub fn new() -> Self {
        Self {
            words: Box::new([0; REGISTER_WORDS]),
        }
    }

    /// Reads the register at `byte_offset` (out-of-range reads as 0).
    #[must_use]
    pub fn read(&self, byte_offset: usize) -> u32 {
        self.words.get(byte_offset / 4).copied().unwrap_or(0)
    }

    /// Writes the register at `byte_offset` (out-of-range is ignored).
    pub fn write(&mut self, byte_offset: usize, value: u32) {
        if let Some(word) = self.words.get_mut(byte_offset / 4) {
            *word = value;
        }
    }

    /// Guest address of the config struct.
    #[must_use]
    pub fn config_struct_address(&self) -> u64 {
        extend_offset(self.read(offset::SET_CONFIG_STRUCT_OFFSET))
    }

    /// The output-surface plane offsets.
    #[must_use]
    pub fn output_surface(&self) -> PlaneOffsets {
        PlaneOffsets {
            luma: extend_offset(self.read(offset::SET_OUTPUT_SURFACE)),
            chroma_u: extend_offset(self.read(offset::SET_OUTPUT_SURFACE + 4)),
            chroma_v: extend_offset(self.read(offset::SET_OUTPUT_SURFACE + 8)),
        }
    }

    /// The source-surface plane offsets for `slot` (0..[`SLOTS`]) and `frame`
    /// (0..[`FRAMES_PER_SLOT`]; 0 is the current frame). Out-of-range returns
    /// all-zero offsets.
    #[must_use]
    pub fn surface_offsets(&self, slot: usize, frame: usize) -> PlaneOffsets {
        if slot >= SLOTS || frame >= FRAMES_PER_SLOT {
            return PlaneOffsets::default();
        }
        let base =
            offset::SET_SURFACE_SLOT + (slot * FRAMES_PER_SLOT + frame) * PLANE_OFFSETS_BYTES;
        PlaneOffsets {
            luma: extend_offset(self.read(base)),
            chroma_u: extend_offset(self.read(base + 4)),
            chroma_v: extend_offset(self.read(base + 8)),
        }
    }

    /// The byte offset of the `Execute` register.
    #[must_use]
    pub const fn execute_offset() -> usize {
        offset::EXECUTE
    }
}

#[cfg(test)]
mod tests {
    use super::{PlaneOffsets, VicRegisters, offset};

    #[test]
    fn config_and_output_addresses_extend_by_8() {
        let mut regs = VicRegisters::new();
        regs.write(offset::SET_CONFIG_STRUCT_OFFSET, 0x1234);
        assert_eq!(regs.config_struct_address(), 0x1234 << 8);

        regs.write(offset::SET_OUTPUT_SURFACE, 0x10);
        regs.write(offset::SET_OUTPUT_SURFACE + 4, 0x20);
        regs.write(offset::SET_OUTPUT_SURFACE + 8, 0x30);
        assert_eq!(
            regs.output_surface(),
            PlaneOffsets {
                luma: 0x10 << 8,
                chroma_u: 0x20 << 8,
                chroma_v: 0x30 << 8
            }
        );
    }

    #[test]
    fn surface_offsets_index_slot_and_frame() {
        let mut regs = VicRegisters::new();
        // Slot 1, frame 0: base = 0x400 + (1*8 + 0)*12 = 0x460.
        regs.write(0x460, 0x100);
        regs.write(0x460 + 4, 0x200);
        assert_eq!(
            regs.surface_offsets(1, 0),
            PlaneOffsets {
                luma: 0x100 << 8,
                chroma_u: 0x200 << 8,
                chroma_v: 0
            }
        );
        // Out-of-range is all-zero.
        assert_eq!(regs.surface_offsets(8, 0), PlaneOffsets::default());
    }
}
