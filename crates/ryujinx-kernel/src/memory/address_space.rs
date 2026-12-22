// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Per-process virtual address-space region layout. Mirrors the region
//! computation in C# `KPageTableBase.InitializeForProcess` /
//! `CreateUserAddressSpace`.
//!
//! Given the address-space type, the code region, and ASLR offsets, this lays
//! out the alias, heap, stack, TLS/IO, and ASLR regions. It is a pure function
//! of its inputs (the caller supplies ASLR offsets, zero when disabled), so it
//! is fully testable without a running process.

use ryujinx_horizon_common::{Result as ResultCode, kernel_result};

/// 2 MiB region alignment used by the kernel address-space layout.
pub const REGION_ALIGNMENT: u64 = 0x20_0000;

/// Standard base address of a loaded program's code region.
///
/// The `AArch64` 39-bit user layout places code at `0x800_0000`; mirrors the
/// `code_address` Ryujinx passes when it builds a process's address space from
/// the loaded image.
pub const PROGRAM_CODE_BASE: u64 = 0x800_0000;

/// 39-bit user address space end (512 GiB), the standard Switch process width.
pub const PROGRAM_ADDRESS_SPACE_END: u64 = 0x80_0000_0000;

/// The width of a process's virtual address space. Mirrors the
/// `ProcessCreationFlags` address-space mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddressSpaceType {
    /// 32-bit address space with an alias region.
    Addr32Bit,
    /// 36-bit ("64-bit deprecated") address space.
    Addr64BitDeprecated,
    /// 32-bit address space without an alias region.
    Addr32BitWithoutAlias,
    /// 39-bit (or reserved-size) address space.
    Addr64Bit,
}

/// Inputs to the address-space layout computation.
#[derive(Debug, Clone, Copy)]
pub struct AddressSpaceConfig {
    /// Address-space width/type.
    pub as_type: AddressSpaceType,
    /// Start of the usable address space.
    pub addr_space_start: u64,
    /// End of the usable address space (may be tightened for `Addr64Bit`).
    pub addr_space_end: u64,
    /// Base address of the process's code.
    pub code_address: u64,
    /// Size of the process's code.
    pub code_size: u64,
    /// `true` for a 12 GiB memory configuration (larger heap region).
    pub memory_12gib: bool,
    /// Reserved address-space size (caps the `Addr64Bit` width).
    pub reserved_address_space_size: u64,
    /// Enables the extra alias-region size.
    pub enable_alias_region_extra_size: bool,
    /// ASLR offsets for `[alias, heap, stack, tls_io]`; all zero when ASLR is
    /// disabled.
    pub aslr_offsets: [u64; 4],
}

/// The computed region boundaries of a process address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddressSpaceLayout {
    /// Usable address-space bounds.
    pub addr_space_start: u64,
    /// Usable address-space bounds.
    pub addr_space_end: u64,
    /// Code region.
    pub code_region_start: u64,
    /// Code region.
    pub code_region_end: u64,
    /// Alias (IPC) region.
    pub alias_region_start: u64,
    /// Alias (IPC) region.
    pub alias_region_end: u64,
    /// Heap region.
    pub heap_region_start: u64,
    /// Heap region.
    pub heap_region_end: u64,
    /// Stack region.
    pub stack_region_start: u64,
    /// Stack region.
    pub stack_region_end: u64,
    /// TLS/IO region.
    pub tls_io_region_start: u64,
    /// TLS/IO region.
    pub tls_io_region_end: u64,
    /// ASLR region.
    pub aslr_region_start: u64,
    /// ASLR region.
    pub aslr_region_end: u64,
    /// Extra alias-region size (0 unless enabled).
    pub alias_region_extra_size: u64,
}

#[derive(Default, Clone, Copy)]
struct Region {
    start: u64,
    end: u64,
    size: u64,
    aslr_offset: u64,
}

/// Sequences `rhs` after `lhs` (or vice-versa) based on ASLR offset. Mirrors C#
/// `SortRegion`.
const fn sort_region(lhs: &mut Region, rhs: &mut Region, check_for_equality: bool) {
    let lhs_first = if check_for_equality {
        lhs.aslr_offset <= rhs.aslr_offset
    } else {
        lhs.aslr_offset < rhs.aslr_offset
    };
    if lhs_first {
        rhs.start += lhs.size;
        rhs.end += lhs.size;
    } else {
        lhs.start += rhs.size;
        lhs.end += rhs.size;
    }
}

const fn align_down(value: u64, align: u64) -> u64 {
    value & !(align - 1)
}

const fn align_up(value: u64, align: u64) -> u64 {
    (value + (align - 1)) & !(align - 1)
}

/// Computes the process address-space region layout.
///
/// # Errors
///
/// Returns [`kernel_result::OUT_OF_MEMORY`] if the mappable region cannot fit
/// the alias/heap/stack/TLS regions.
#[allow(clippy::too_many_lines)]
pub fn create_user_address_space(
    cfg: &AddressSpaceConfig,
) -> Result<AddressSpaceLayout, ResultCode> {
    let mut addr_space_end = cfg.addr_space_end;
    let end_addr = cfg.code_address + cfg.code_size;
    let heap_size = if cfg.memory_12gib {
        0x3_0000_0000
    } else {
        0x1_8000_0000
    };

    let mut alias = Region::default();
    let mut heap = Region::default();
    let mut stack = Region::default();
    let mut tls_io = Region::default();
    let mut alias_region_extra_size = 0u64;

    let code_region_start;
    let code_region_size;
    let aslr_region_start;
    let aslr_region_end;
    let stack_and_tls_io_start;
    let stack_and_tls_io_end;

    match cfg.as_type {
        AddressSpaceType::Addr32Bit => {
            alias.size = 0x4000_0000;
            heap.size = 0x4000_0000;
            code_region_start = 0x20_0000;
            code_region_size = 0x3fe0_0000;
            aslr_region_start = 0x20_0000;
            aslr_region_end = aslr_region_start + 0xffe0_0000;
            stack_and_tls_io_start = 0x20_0000;
            stack_and_tls_io_end = 0x4000_0000;
        }
        AddressSpaceType::Addr64BitDeprecated => {
            alias.size = 0x1_8000_0000;
            heap.size = heap_size;
            code_region_start = 0x800_0000;
            code_region_size = 0x7800_0000;
            aslr_region_start = 0x800_0000;
            aslr_region_end = aslr_region_start + 0xf_f800_0000;
            stack_and_tls_io_start = 0x800_0000;
            stack_and_tls_io_end = 0x8000_0000;
        }
        AddressSpaceType::Addr32BitWithoutAlias => {
            alias.size = 0;
            heap.size = 0x8000_0000;
            code_region_start = 0x20_0000;
            code_region_size = 0x3fe0_0000;
            aslr_region_start = 0x20_0000;
            aslr_region_end = aslr_region_start + 0xffe0_0000;
            stack_and_tls_io_start = 0x20_0000;
            stack_and_tls_io_end = 0x4000_0000;
        }
        AddressSpaceType::Addr64Bit => {
            code_region_start = align_down(cfg.code_address, REGION_ALIGNMENT);
            code_region_size = align_up(end_addr, REGION_ALIGNMENT) - code_region_start;
            aslr_region_start = 0x800_0000;
            heap.size = heap_size;
            stack_and_tls_io_start = 0;
            stack_and_tls_io_end = 0;

            if cfg.reserved_address_space_size < addr_space_end {
                let width = cfg.reserved_address_space_size.ilog2();
                alias.size = 1u64 << (width - 3);
                stack.size = 1u64 << (width - 8);
                tls_io.size = 1u64 << (width - 3);
                addr_space_end = 1u64 << width;
                aslr_region_end = addr_space_end;
            } else {
                alias.size = 0x10_0000_0000;
                stack.size = 0x8000_0000;
                tls_io.size = 0x10_0000_0000;
                aslr_region_end = aslr_region_start + 0x7f_f800_0000;
            }

            if cfg.enable_alias_region_extra_size {
                alias_region_extra_size = addr_space_end / 8;
                alias.size += alias_region_extra_size;
            }
        }
    }

    let code_region_end = code_region_start + code_region_size;

    let (map_base_address, map_available_size) =
        if code_region_start - aslr_region_start >= addr_space_end - code_region_end {
            (aslr_region_start, code_region_start - aslr_region_start)
        } else {
            (code_region_end, addr_space_end - code_region_end)
        };

    let map_total_size = alias.size + heap.size + stack.size + tls_io.size;
    if map_available_size < map_total_size {
        return Err(kernel_result::OUT_OF_MEMORY);
    }

    alias.aslr_offset = cfg.aslr_offsets[0];
    heap.aslr_offset = cfg.aslr_offsets[1];
    stack.aslr_offset = cfg.aslr_offsets[2];
    tls_io.aslr_offset = cfg.aslr_offsets[3];

    // Regions are sorted by ASLR offset; with ASLR disabled the order is alias,
    // heap, stack, then TLS/IO.
    for region in [&mut alias, &mut heap, &mut stack, &mut tls_io] {
        region.start = map_base_address + region.aslr_offset;
        region.end = region.start + region.size;
    }

    sort_region(&mut alias, &mut heap, true);

    if stack.size != 0 {
        stack.start = map_base_address + stack.aslr_offset;
        stack.end = stack.start + stack.size;
        sort_region(&mut alias, &mut stack, false);
        sort_region(&mut heap, &mut stack, false);
    } else {
        stack.start = stack_and_tls_io_start;
        stack.end = stack_and_tls_io_end;
    }

    if tls_io.size != 0 {
        tls_io.start = map_base_address + tls_io.aslr_offset;
        tls_io.end = tls_io.start + tls_io.size;
        sort_region(&mut alias, &mut tls_io, false);
        sort_region(&mut heap, &mut tls_io, false);
        if stack.size != 0 {
            sort_region(&mut stack, &mut tls_io, false);
        }
    } else {
        tls_io.start = stack_and_tls_io_start;
        tls_io.end = stack_and_tls_io_end;
    }

    Ok(AddressSpaceLayout {
        addr_space_start: cfg.addr_space_start,
        addr_space_end,
        code_region_start,
        code_region_end,
        alias_region_start: alias.start,
        alias_region_end: alias.end,
        heap_region_start: heap.start,
        heap_region_end: heap.end,
        stack_region_start: stack.start,
        stack_region_end: stack.end,
        tls_io_region_start: tls_io.start,
        tls_io_region_end: tls_io.end,
        aslr_region_start,
        aslr_region_end,
        alias_region_extra_size,
    })
}

/// Builds the 39-bit user address-space layout for a program whose code (the
/// laid-out image) spans `code_size` bytes.
///
/// The code region is placed at [`PROGRAM_CODE_BASE`] and the
/// alias/heap/stack/TLS regions are laid out after it, with ASLR disabled.
/// Mirrors the layout Ryujinx computes from a loaded image's size when it
/// creates the process address space, and is the single source of truth both
/// the JIT's host-mapped space and the kernel process bind to (they must agree
/// on region boundaries to share one backing store).
///
/// # Panics
///
/// Panics only if `code_size` is so large the code region cannot fit the
/// mappable regions -- impossible for any real program image.
#[must_use]
pub fn program_address_space_layout(code_size: u64) -> AddressSpaceLayout {
    program_address_space_layout_with_dram(code_size, false)
}

/// Builds the 64-bit user address-space layout with optional 12 GiB extended
/// DRAM heap sizing (`0x3_0000_0000` virtual heap region instead of 6 GiB).
///
/// # Panics
///
/// Panics only if `code_size` is so large the code region cannot fit the
/// mappable regions -- impossible for any real program image.
#[must_use]
pub fn program_address_space_layout_with_dram(
    code_size: u64,
    memory_12gib: bool,
) -> AddressSpaceLayout {
    create_user_address_space(&AddressSpaceConfig {
        as_type: AddressSpaceType::Addr64Bit,
        addr_space_start: 0,
        addr_space_end: PROGRAM_ADDRESS_SPACE_END,
        code_address: PROGRAM_CODE_BASE,
        code_size,
        memory_12gib,
        reserved_address_space_size: u64::MAX,
        enable_alias_region_extra_size: false,
        aslr_offsets: [0; 4],
    })
    .expect("program address-space layout fits any real image size")
}

/// Builds the Switch 2 (`Ounce`) 64-bit user address-space layout with 12 GiB
/// DRAM virtual heap sizing (`0x3_0000_0000`) and extra alias region
/// (`128 GiB` total alias region).
///
/// # Panics
///
/// Panics only if `code_size` is so large the code region cannot fit the
/// mappable regions.
#[must_use]
pub fn program_address_space_layout_switch2(code_size: u64) -> AddressSpaceLayout {
    create_user_address_space(&AddressSpaceConfig {
        as_type: AddressSpaceType::Addr64Bit,
        addr_space_start: 0,
        addr_space_end: PROGRAM_ADDRESS_SPACE_END,
        code_address: PROGRAM_CODE_BASE,
        code_size,
        memory_12gib: true,
        reserved_address_space_size: u64::MAX,
        enable_alias_region_extra_size: true,
        aslr_offsets: [0; 4],
    })
    .expect("Switch 2 address-space layout fits any real image size")
}

/// Builds the 36-bit ("64-bit deprecated", NPDM `address_space_type == 1`)
/// user address-space layout for early 64-bit titles.
///
/// Used by titles such as *Breath of the Wild* v1.0.0 whose SDK encodes 36-bit
/// HIPC buffer descriptors. Mirrors Horizon's
/// `AddressSpaceType::Addr64BitDeprecated`: `code`, `stack`, and `tls_io` share
/// `[0x800_0000, 0x8000_0000)`, followed by a 6 GiB alias region and 6 GiB heap
/// region, all strictly below `0x10_0000_0000` (64 GiB).
///
/// # Panics
///
/// Panics only if `code_size` exceeds the 36-bit code region.
#[must_use]
pub fn program_address_space_layout_64_deprecated(code_size: u64) -> AddressSpaceLayout {
    program_address_space_layout_64_deprecated_with_dram(code_size, false)
}

/// Builds the 36-bit ("64-bit deprecated") user address-space layout with
/// optional 12 GiB extended DRAM heap sizing.
///
/// # Panics
///
/// Panics only if `code_size` exceeds the 36-bit code region.
#[must_use]
pub fn program_address_space_layout_64_deprecated_with_dram(
    code_size: u64,
    memory_12gib: bool,
) -> AddressSpaceLayout {
    create_user_address_space(&AddressSpaceConfig {
        as_type: AddressSpaceType::Addr64BitDeprecated,
        addr_space_start: 0,
        addr_space_end: 0x10_0000_0000,
        code_address: PROGRAM_CODE_BASE,
        code_size,
        memory_12gib,
        reserved_address_space_size: u64::MAX,
        enable_alias_region_extra_size: false,
        aslr_offsets: [0; 4],
    })
    .expect("36-bit deprecated program address-space layout fits any real image size")
}

/// Builds the 32-bit user address-space layout for an `AArch32` program.
///
/// Mirrors Horizon's `AddressSpaceType::Addr32Bit` (with alias region) or
/// `AddressSpaceType::Addr32BitWithoutAlias` (2 GiB heap, no alias), with code,
/// stack, and TLS sharing `[0x20_0000, 0x4000_0000)` and heap/alias above it
/// within the 4 GiB 32-bit virtual space.
///
/// # Panics
///
/// Panics only if `code_size` exceeds the 32-bit code region.
#[must_use]
pub fn program_address_space_layout_32(code_size: u64, has_alias: bool) -> AddressSpaceLayout {
    create_user_address_space(&AddressSpaceConfig {
        as_type: if has_alias {
            AddressSpaceType::Addr32Bit
        } else {
            AddressSpaceType::Addr32BitWithoutAlias
        },
        addr_space_start: 0,
        addr_space_end: 0x1_0000_0000,
        code_address: 0x20_0000,
        code_size,
        memory_12gib: false,
        reserved_address_space_size: u64::MAX,
        enable_alias_region_extra_size: false,
        aslr_offsets: [0; 4],
    })
    .expect("32-bit program address-space layout fits any real image size")
}

#[cfg(test)]
mod tests {
    use super::{
        AddressSpaceConfig, AddressSpaceType, PROGRAM_CODE_BASE, REGION_ALIGNMENT,
        create_user_address_space, program_address_space_layout,
    };

    #[test]
    fn addr64bit_no_aslr_layout_is_deterministic() {
        let cfg = AddressSpaceConfig {
            as_type: AddressSpaceType::Addr64Bit,
            addr_space_start: 0,
            addr_space_end: 0x80_0000_0000, // 39-bit
            code_address: 0x800_0000,
            code_size: 0x20_0000,
            memory_12gib: false,
            reserved_address_space_size: u64::MAX, // use the non-reserved branch
            enable_alias_region_extra_size: false,
            aslr_offsets: [0; 4],
        };
        let l = create_user_address_space(&cfg).unwrap();

        // Code region: 0x8000000 .. 0x8200000.
        assert_eq!(l.code_region_start, 0x800_0000);
        assert_eq!(l.code_region_end, 0x820_0000);
        let base = l.code_region_end;

        // With ASLR off the SortRegion sequence yields tls_io, stack, alias, heap.
        assert_eq!(l.tls_io_region_start, base);
        assert_eq!(l.tls_io_region_end, base + 0x10_0000_0000);
        assert_eq!(l.stack_region_start, base + 0x10_0000_0000);
        assert_eq!(l.stack_region_end, base + 0x10_8000_0000);
        assert_eq!(l.alias_region_start, base + 0x10_8000_0000);
        assert_eq!(l.alias_region_end, base + 0x20_8000_0000);
        assert_eq!(l.heap_region_start, base + 0x20_8000_0000);
        assert_eq!(l.heap_region_end, base + 0x22_0000_0000);

        // Regions tile [base, base + total) with no overlap.
        let total = 0x10_0000_0000 + 0x8000_0000 + 0x10_0000_0000 + 0x1_8000_0000;
        assert_eq!(l.heap_region_end - base, total);
    }

    #[test]
    fn addr32bit_has_no_stack_or_tls_regions() {
        let cfg = AddressSpaceConfig {
            as_type: AddressSpaceType::Addr32Bit,
            addr_space_start: 0,
            addr_space_end: 0x1_0000_0000,
            code_address: 0x20_0000,
            code_size: 0x10_0000,
            memory_12gib: false,
            reserved_address_space_size: u64::MAX,
            enable_alias_region_extra_size: false,
            aslr_offsets: [0; 4],
        };
        let l = create_user_address_space(&cfg).unwrap();
        // Stack/TLS fall back to the fixed stack-and-tls window.
        assert_eq!(l.stack_region_start, 0x20_0000);
        assert_eq!(l.stack_region_end, 0x4000_0000);
        assert_eq!(l.tls_io_region_start, 0x20_0000);
        assert_eq!(l.tls_io_region_end, 0x4000_0000);
    }

    #[test]
    fn out_of_memory_when_regions_do_not_fit() {
        let cfg = AddressSpaceConfig {
            as_type: AddressSpaceType::Addr64Bit,
            addr_space_start: 0,
            addr_space_end: 0x1000_0000, // far too small
            code_address: 0x800_0000,
            code_size: 0x20_0000,
            memory_12gib: false,
            reserved_address_space_size: u64::MAX,
            enable_alias_region_extra_size: false,
            aslr_offsets: [0; 4],
        };
        assert!(create_user_address_space(&cfg).is_err());
    }

    #[test]
    fn program_layout_sizes_code_region_to_the_image() {
        // A ~3.4 MiB image: the code region is placed at the program code base
        // and rounded up to the 2 MiB region alignment, fitting the whole image.
        let image_size = 0x36_9000;
        let l = program_address_space_layout(image_size);
        assert_eq!(l.code_region_start, PROGRAM_CODE_BASE);
        assert!(
            l.code_region_end >= PROGRAM_CODE_BASE + image_size,
            "code region must contain the whole image"
        );
        assert_eq!(
            l.code_region_end,
            (PROGRAM_CODE_BASE + image_size).next_multiple_of(REGION_ALIGNMENT),
            "code region end is the image end rounded to region alignment"
        );
        // The TLS/stack regions follow the code region, so they never overlap it.
        assert!(l.tls_io_region_start >= l.code_region_end);
        assert!(l.stack_region_start >= l.code_region_end);
        assert!(l.heap_region_start >= l.code_region_end);
    }
}
