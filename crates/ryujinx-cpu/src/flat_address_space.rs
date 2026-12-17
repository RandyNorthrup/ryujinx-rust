// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A flat, contiguous guest address space backed by a host allocation.
//!
//! This is the simplest concrete [`MemoryManager`]: the guest region
//! `[guest_base, guest_base + size)` maps linearly onto a host byte buffer, so a
//! guest virtual address `va` is stored at `bytes[va - guest_base]`. It is
//! shared between the JIT and the kernel:
//!
//! - The JIT reads/writes guest memory as `memory_base + va` (see
//!   [`NativeContext::set_memory_base`]); [`native_memory_base`] returns the
//!   value to install so that translation lands in this buffer.
//! - The kernel services memory-touching SVCs through the [`MemoryManager`]
//!   methods (and via [`crate::NativeGuestContext`]).
//!
//! The full host-mapped, page-table-backed address space (lazy commit, guard
//! pages, tracking) is a later refinement; this flat model is correct for a
//! single contiguous region.
//!
//! [`native_memory_base`]: FlatAddressSpace::native_memory_base
//! [`NativeContext::set_memory_base`]: armeilleure::state::NativeContext::set_memory_base

use armeilleure::memory::{MemoryManager, MemoryManagerType};
use armeilleure::state::V128;

/// A contiguous guest address space backed by a host `Vec<u8>`.
pub struct FlatAddressSpace {
    bytes: Vec<u8>,
    guest_base: u64,
}

impl FlatAddressSpace {
    /// Create a `size`-byte address space whose lowest guest address is
    /// `guest_base`.
    #[must_use]
    pub fn new(guest_base: u64, size: usize) -> Self {
        Self {
            bytes: vec![0; size],
            guest_base,
        }
    }

    /// Lowest guest virtual address mapped by this space.
    #[must_use]
    pub const fn guest_base(&self) -> u64 {
        self.guest_base
    }

    /// Size of the address space in bytes.
    #[must_use]
    pub fn size(&self) -> usize {
        self.bytes.len()
    }

    /// The value to install as the JIT's `NativeContext` memory base so that a
    /// guest virtual address `va` is accessed at `&bytes[va - guest_base]`.
    ///
    /// Equals `host_ptr - guest_base`; the JIT computes `memory_base + va`.
    #[must_use]
    pub fn native_memory_base(&self) -> u64 {
        (self.bytes.as_ptr() as u64).wrapping_sub(self.guest_base)
    }

    /// Byte offset of guest address `va` into the backing buffer.
    ///
    /// # Panics
    ///
    /// Panics if `va` is outside `[guest_base, guest_base + size)`.
    fn offset(&self, va: u64) -> usize {
        let off = va
            .checked_sub(self.guest_base)
            .expect("guest address below base");
        let off = usize::try_from(off).expect("guest offset overflow");
        assert!(off < self.bytes.len(), "guest address out of range");
        off
    }
}

impl MemoryManager for FlatAddressSpace {
    fn address_space_bits(&self) -> i32 {
        // Enough bits to cover guest_base + size.
        let top = self.guest_base + self.bytes.len() as u64;
        i32::try_from(64 - top.leading_zeros()).unwrap_or(64)
    }

    fn page_table_pointer(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    fn manager_type(&self) -> MemoryManagerType {
        MemoryManagerType::SoftwarePageTable
    }

    fn read_u8(&self, va: u64) -> u8 {
        self.bytes[self.offset(va)]
    }

    fn read_u16(&self, va: u64) -> u16 {
        let o = self.offset(va);
        u16::from_le_bytes([self.bytes[o], self.bytes[o + 1]])
    }

    fn read_u32(&self, va: u64) -> u32 {
        let o = self.offset(va);
        u32::from_le_bytes(core::array::from_fn(|i| self.bytes[o + i]))
    }

    fn read_u64(&self, va: u64) -> u64 {
        let o = self.offset(va);
        u64::from_le_bytes(core::array::from_fn(|i| self.bytes[o + i]))
    }

    fn read_v128(&self, va: u64) -> V128 {
        V128::from_u64(self.read_u64(va), self.read_u64(va + 8))
    }

    fn write_u8(&mut self, va: u64, value: u8) {
        let o = self.offset(va);
        self.bytes[o] = value;
    }

    fn write_u16(&mut self, va: u64, value: u16) {
        let o = self.offset(va);
        self.bytes[o..o + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn write_u32(&mut self, va: u64, value: u32) {
        let o = self.offset(va);
        self.bytes[o..o + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn write_u64(&mut self, va: u64, value: u64) {
        let o = self.offset(va);
        self.bytes[o..o + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn write_v128(&mut self, va: u64, value: V128) {
        self.write_u64(va, value.get_u64_e0());
        self.write_u64(va + 8, value.get_u64_e1());
    }

    fn is_mapped(&self, va: u64) -> bool {
        va >= self.guest_base && (va - self.guest_base) < self.bytes.len() as u64
    }

    fn signal_memory_tracking(&self, _va: u64, _size: u64, _write: bool) {}
}

#[cfg(test)]
mod tests {
    use super::FlatAddressSpace;
    use armeilleure::memory::MemoryManager;
    use armeilleure::state::NativeContext;
    use armeilleure::translation::Translator;

    fn reader(base: u64, words: &'static [u32]) -> impl Fn(u64) -> Option<u32> {
        move |addr: u64| {
            let index = usize::try_from(addr.checked_sub(base)? / 4).ok()?;
            words.get(index).copied()
        }
    }

    #[test]
    fn host_and_manager_views_agree() {
        let mut mem = FlatAddressSpace::new(0x8000_0000, 0x1000);
        mem.write_u64(0x8000_0010, 0xDEAD_BEEF_CAFE_F00D);
        assert_eq!(mem.read_u64(0x8000_0010), 0xDEAD_BEEF_CAFE_F00D);
        assert!(mem.is_mapped(0x8000_0000));
        assert!(!mem.is_mapped(0x8000_1000));
    }

    /// M6.3c: the exclusive monitor (LDXR/STXR) works through the JIT -- the
    /// prerequisite for `svcArbitrateLock`. A guest loads-exclusive, modifies,
    /// and stores-exclusive; with no intervening write the store succeeds.
    #[test]
    fn jit_guest_exclusive_load_store_round_trip() {
        // Guest at 0x9000_0000:
        //   LDXR X0, [X1]       ; 0xC85F_7C20  load-exclusive, arm the monitor
        //   ADD  X0, X0, #1     ; 0x9100_0400
        //   STXR W2, X0, [X1]   ; 0xC802_7C20  store-exclusive (W2 = 0 on success)
        //   RET                 ; 0xD65F_03C0
        const CODE: [u32; 4] = [0xC85F_7C20, 0x9100_0400, 0xC802_7C20, 0xD65F_03C0];

        let mut mem = FlatAddressSpace::new(0x8000_0000, 0x1000);
        mem.write_u64(0x8000_0000, 0x1111);

        let ctx = NativeContext::new();
        ctx.set_memory_base(mem.native_memory_base());
        ctx.set_x(1, 0x8000_0000);
        ctx.set_x(30, 0);

        let translator = Translator::new();
        let func = translator
            .translate(0x9000_0000, true, reader(0x9000_0000, &CODE))
            .expect("translate guest");
        // SAFETY: matching guest ABI; `ctx`/`mem` live for the call.
        unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(ctx.get_x(0), 0x1112, "LDXR loaded then ADD incremented");
        assert_eq!(
            mem.read_u64(0x8000_0000),
            0x1112,
            "STXR committed the value"
        );
        assert_eq!(ctx.get_x(2), 0, "STXR status register reports success");
    }

    #[test]
    fn jit_guest_load_reads_preexisting_memory() {
        // Guest at 0x9000_0000:  LDR X2, [X0] ; RET
        const CODE: [u32; 2] = [0xF940_0002, 0xD65F_03C0];

        let mut mem = FlatAddressSpace::new(0x8000_0000, 0x1000);
        mem.write_u64(0x8000_0000, 0x0011_2233_4455_6677);

        let ctx = NativeContext::new();
        ctx.set_memory_base(mem.native_memory_base());
        ctx.set_x(0, 0x8000_0000);
        ctx.set_x(30, 0);

        let translator = Translator::new();
        let func = translator
            .translate(0x9000_0000, true, reader(0x9000_0000, &CODE))
            .expect("translate guest");
        // SAFETY: matching guest ABI; `ctx`/`mem` live for the call.
        unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(
            ctx.get_x(2),
            0x0011_2233_4455_6677,
            "LDR reads guest memory"
        );
    }

    #[test]
    fn jit_guest_store_writes_memory() {
        // Guest at 0x9000_0000:  STR X1, [X0] ; RET
        const CODE: [u32; 2] = [0xF900_0001, 0xD65F_03C0];

        let mem = FlatAddressSpace::new(0x8000_0000, 0x1000);
        let ctx = NativeContext::new();
        ctx.set_memory_base(mem.native_memory_base());
        ctx.set_x(0, 0x8000_0000);
        ctx.set_x(1, 0x0011_2233_4455_6677);
        ctx.set_x(30, 0);

        let translator = Translator::new();
        let func = translator
            .translate(0x9000_0000, true, reader(0x9000_0000, &CODE))
            .expect("translate guest");
        // SAFETY: matching guest ABI; `ctx`/`mem` live for the call.
        unsafe { func.execute(ctx.base_ptr()) };

        assert_eq!(
            mem.read_u64(0x8000_0000),
            0x0011_2233_4455_6677,
            "STR writes guest memory"
        );
    }

    /// M6.3: JIT-compiled guest memory accesses land in the shared address
    /// space. A guest `STR`/`LDR` round-trips a value, and the same bytes are
    /// visible through the `MemoryManager` (the kernel's view).
    #[test]
    fn jit_guest_load_store_hits_flat_address_space() {
        // Guest data region at 0x8000_0000; guest code at 0x9000_0000:
        //   STR X1, [X0]   ; 0xF900_0001
        //   LDR X2, [X0]   ; 0xF940_0002
        //   RET            ; 0xD65F_03C0
        const CODE: [u32; 3] = [0xF900_0001, 0xF940_0002, 0xD65F_03C0];

        let mem = FlatAddressSpace::new(0x8000_0000, 0x1000);
        let ctx = NativeContext::new();
        ctx.set_memory_base(mem.native_memory_base());
        ctx.set_x(0, 0x8000_0000); // data address
        ctx.set_x(1, 0x0011_2233_4455_6677); // value to store
        ctx.set_x(30, 0); // return address

        let translator = Translator::new();
        let func = translator
            .translate(0x9000_0000, true, reader(0x9000_0000, &CODE))
            .expect("translate guest");

        // SAFETY: matching guest ABI; `ctx` and `mem` are live for the call.
        unsafe { func.execute(ctx.base_ptr()) };

        // The store reached memory and the load read it back into X2.
        assert_eq!(
            ctx.get_x(2),
            0x0011_2233_4455_6677,
            "LDR reads what STR wrote"
        );
        assert_eq!(
            mem.read_u64(0x8000_0000),
            0x0011_2233_4455_6677,
            "the kernel's MemoryManager view sees the same bytes"
        );
    }
}
