// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Instruction cache invalidation for JIT code.
//!
//! On `x86/x86_64` this is a no-op (coherent I/D caches).
//! On `AArch64`, we issue the `dc cvau` / `ic ivau` / `dsb` / `isb` sequence.

/// Invalidate the instruction cache for a range of memory.
///
/// Must be called after writing new code into executable memory,
/// before the code is executed, on architectures with non-coherent
/// instruction caches (i.e. `AArch64`).
///
/// # Safety
///
/// `ptr` must point to a valid, mapped memory region of at least `size` bytes.
#[cfg(target_arch = "aarch64")]
pub const unsafe fn invalidate(ptr: *const u8, size: usize) {
    // SAFETY: Caller guarantees the pointer and size are valid.
    // The inline assembly uses standard ARM cache maintenance instructions.
    unsafe {
        invalidate_aarch64(ptr, size);
    }
}

/// Invalidate the instruction cache for a range of memory.
///
/// On `x86/x86_64`, the I-cache is coherent with the D-cache so this is a no-op.
///
/// # Safety
///
/// `_ptr` must point to a valid, mapped memory region of at least `_size` bytes.
#[cfg(not(target_arch = "aarch64"))]
pub const unsafe fn invalidate(_ptr: *const u8, _size: usize) {}

/// AArch64 cache maintenance: clean data cache, invalidate instruction cache.
///
/// This implements the standard ARM sequence:
///   dc cvau  -- clean data cache by virtual address to point of unification
///   dsb ish  -- data synchronization barrier
///   ic ivau  -- invalidate instruction cache by VA to PoU
///   dsb ish  -- data synchronization barrier
///   isb      -- instruction synchronization barrier
#[cfg(target_arch = "aarch64")]
unsafe fn invalidate_aarch64(ptr: *const u8, size: usize) {
    use std::arch::asm;

    if size == 0 {
        return;
    }

    // Read CTR_EL0 to get cache line sizes.
    let ctr_el0: u64;
    // SAFETY: Reading CTR_EL0 is always safe from user space on AArch64.
    unsafe {
        asm!("mrs {}, ctr_el0", out(reg) ctr_el0, options(nomem, nostack));
    }

    // DminLine: bits [19:16] -- log2 of number of words in smallest D-cache line.
    let dline_shift = ((ctr_el0 >> 16) & 0xF) + 2; // +2 for word->byte
    let dline_size = 1usize << dline_shift;

    // IminLine: bits [3:0] -- log2 of number of words in smallest I-cache line.
    let iline_shift = (ctr_el0 & 0xF) + 2;
    let iline_size = 1usize << iline_shift;

    let start = ptr as usize;
    let end = start + size;

    // Clean data cache.
    let mut addr = start & !(dline_size - 1);
    while addr < end {
        // SAFETY: addr is within the valid range [ptr, ptr+size) aligned to
        // cache line boundary.
        unsafe {
            asm!("dc cvau, {}", in(reg) addr, options(nostack));
        }
        addr += dline_size;
    }

    // SAFETY: barrier instruction, always safe.
    unsafe {
        asm!("dsb ish", options(nostack));
    }

    // Invalidate instruction cache.
    addr = start & !(iline_size - 1);
    while addr < end {
        // SAFETY: addr is within the valid range.
        unsafe {
            asm!("ic ivau, {}", in(reg) addr, options(nostack));
        }
        addr += iline_size;
    }

    // SAFETY: barrier instructions, always safe.
    unsafe {
        asm!("dsb ish", options(nostack));
        asm!("isb", options(nostack));
    }
}
