// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Memory state. Mirrors C# `MemoryState`.
//!
//! A `MemoryState` packs a state index in the low 8 bits with a set of
//! capability flag bits (bits 8-27) describing what operations the state
//! permits (mapping, IPC sends, device mapping, etc.). Because the low byte is
//! an integer subfield rather than independent bits, this is modelled as a
//! newtype over `u32` with named constants rather than a `bitflags` set.

/// The packed memory-state value of a region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryState(u32);

impl MemoryState {
    // --- Capability flag bits (bits 8-27) ---
    /// The region's permission may be changed.
    pub const PERMISSION_CHANGE_ALLOWED: Self = Self(1 << 8);
    /// Debug syscalls may force the region read/writable.
    pub const FORCE_READ_WRITABLE_BY_DEBUG_SYSCALLS: Self = Self(1 << 9);
    /// IPC send is allowed with buffer type 0.
    pub const IPC_SEND_ALLOWED_TYPE0: Self = Self(1 << 10);
    /// IPC send is allowed with buffer type 3.
    pub const IPC_SEND_ALLOWED_TYPE3: Self = Self(1 << 11);
    /// IPC send is allowed with buffer type 1.
    pub const IPC_SEND_ALLOWED_TYPE1: Self = Self(1 << 12);
    /// The region is mapped.
    pub const MAPPED: Self = Self(1 << 13);
    /// The process permission may be changed.
    pub const PROCESS_PERMISSION_CHANGE_ALLOWED: Self = Self(1 << 14);
    /// The region may be mapped.
    pub const MAP_ALLOWED: Self = Self(1 << 15);
    /// Process code memory may be unmapped.
    pub const UNMAP_PROCESS_CODE_MEMORY_ALLOWED: Self = Self(1 << 16);
    /// The region may back a transfer memory object.
    pub const TRANSFER_MEMORY_ALLOWED: Self = Self(1 << 17);
    /// The physical address may be queried.
    pub const QUERY_PHYSICAL_ADDRESS_ALLOWED: Self = Self(1 << 18);
    /// The region may be device-mapped.
    pub const MAP_DEVICE_ALLOWED: Self = Self(1 << 19);
    /// The region may be device-mapped with alignment.
    pub const MAP_DEVICE_ALIGNED_ALLOWED: Self = Self(1 << 20);
    /// The region may be used as an IPC buffer.
    pub const IPC_BUFFER_ALLOWED: Self = Self(1 << 21);
    /// The region was allocated from a memory pool.
    pub const IS_POOL_ALLOCATED: Self = Self(1 << 22);
    /// The region may be mapped into another process.
    pub const MAP_PROCESS_ALLOWED: Self = Self(1 << 23);
    /// The region's attributes may be changed.
    pub const ATTRIBUTE_CHANGE_ALLOWED: Self = Self(1 << 24);
    /// The region may back a code memory object.
    pub const CODE_MEMORY_ALLOWED: Self = Self(1 << 25);
    /// The region is linearly mapped.
    pub const LINEAR_MAPPED: Self = Self(1 << 26);
    /// The region's permission may be locked.
    pub const PERMISSION_LOCK_ALLOWED: Self = Self(1 << 27);

    // --- Composite states (low byte = index, plus capability flags) ---
    /// Unmapped (free) memory.
    pub const UNMAPPED: Self = Self(0x0);
    /// Memory-mapped I/O.
    pub const IO: Self = Self(Self::MAPPED.0 | 0x1);
    /// Normal memory.
    pub const NORMAL: Self = Self(Self::MAPPED.0 | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0 | 0x2);
    /// Static (read-only) code.
    pub const CODE_STATIC: Self = Self(
        Self::FORCE_READ_WRITABLE_BY_DEBUG_SYSCALLS.0
            | Self::IPC_SEND_ALLOWED_TYPE0.0
            | Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::PROCESS_PERMISSION_CHANGE_ALLOWED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::MAP_DEVICE_ALIGNED_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::MAP_PROCESS_ALLOWED.0
            | Self::LINEAR_MAPPED.0
            | 0x3,
    );
    /// Mutable code (writable data segment of a module).
    pub const CODE_MUTABLE: Self = Self(
        Self::PERMISSION_CHANGE_ALLOWED.0
            | Self::IPC_SEND_ALLOWED_TYPE0.0
            | Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::MAP_ALLOWED.0
            | Self::TRANSFER_MEMORY_ALLOWED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::MAP_DEVICE_ALIGNED_ALLOWED.0
            | Self::IPC_BUFFER_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::MAP_PROCESS_ALLOWED.0
            | Self::ATTRIBUTE_CHANGE_ALLOWED.0
            | Self::CODE_MEMORY_ALLOWED.0
            | Self::LINEAR_MAPPED.0
            | Self::PERMISSION_LOCK_ALLOWED.0
            | 0x4,
    );
    /// Heap memory.
    pub const HEAP: Self = Self(
        Self::PERMISSION_CHANGE_ALLOWED.0
            | Self::IPC_SEND_ALLOWED_TYPE0.0
            | Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::MAP_ALLOWED.0
            | Self::TRANSFER_MEMORY_ALLOWED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::MAP_DEVICE_ALIGNED_ALLOWED.0
            | Self::IPC_BUFFER_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::ATTRIBUTE_CHANGE_ALLOWED.0
            | Self::CODE_MEMORY_ALLOWED.0
            | Self::LINEAR_MAPPED.0
            | 0x5,
    );
    /// Shared memory.
    pub const SHARED_MEMORY: Self =
        Self(Self::MAPPED.0 | Self::IS_POOL_ALLOCATED.0 | Self::LINEAR_MAPPED.0 | 0x6);
    /// Static module code.
    pub const MOD_CODE_STATIC: Self = Self(
        Self::FORCE_READ_WRITABLE_BY_DEBUG_SYSCALLS.0
            | Self::IPC_SEND_ALLOWED_TYPE0.0
            | Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::PROCESS_PERMISSION_CHANGE_ALLOWED.0
            | Self::UNMAP_PROCESS_CODE_MEMORY_ALLOWED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::MAP_DEVICE_ALIGNED_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::MAP_PROCESS_ALLOWED.0
            | Self::LINEAR_MAPPED.0
            | 0x8,
    );
    /// Mutable module code.
    pub const MOD_CODE_MUTABLE: Self = Self(
        Self::PERMISSION_CHANGE_ALLOWED.0
            | Self::IPC_SEND_ALLOWED_TYPE0.0
            | Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::MAP_ALLOWED.0
            | Self::UNMAP_PROCESS_CODE_MEMORY_ALLOWED.0
            | Self::TRANSFER_MEMORY_ALLOWED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::MAP_DEVICE_ALIGNED_ALLOWED.0
            | Self::IPC_BUFFER_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::MAP_PROCESS_ALLOWED.0
            | Self::ATTRIBUTE_CHANGE_ALLOWED.0
            | Self::CODE_MEMORY_ALLOWED.0
            | Self::LINEAR_MAPPED.0
            | Self::PERMISSION_LOCK_ALLOWED.0
            | 0x9,
    );
    /// IPC buffer (type 0).
    pub const IPC_BUFFER0: Self = Self(
        Self::IPC_SEND_ALLOWED_TYPE0.0
            | Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::MAP_DEVICE_ALIGNED_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::LINEAR_MAPPED.0
            | 0xA,
    );
    /// Thread stack.
    pub const STACK: Self = Self(
        Self::IPC_SEND_ALLOWED_TYPE0.0
            | Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::MAP_DEVICE_ALIGNED_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::LINEAR_MAPPED.0
            | 0xB,
    );
    /// Thread-local storage.
    pub const THREAD_LOCAL: Self =
        Self(Self::MAPPED.0 | Self::IS_POOL_ALLOCATED.0 | Self::LINEAR_MAPPED.0 | 0xC);
    /// Isolated transfer memory.
    pub const TRANSFER_MEMORY_ISOLATED: Self = Self(
        Self::IPC_SEND_ALLOWED_TYPE0.0
            | Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::MAP_DEVICE_ALIGNED_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::ATTRIBUTE_CHANGE_ALLOWED.0
            | Self::LINEAR_MAPPED.0
            | 0xD,
    );
    /// Transfer memory.
    pub const TRANSFER_MEMORY: Self = Self(
        Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::MAP_DEVICE_ALIGNED_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::LINEAR_MAPPED.0
            | 0xE,
    );
    /// Process memory (mapped from another process).
    pub const PROCESS_MEMORY: Self = Self(
        Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::LINEAR_MAPPED.0
            | 0xF,
    );
    /// Reserved.
    pub const RESERVED: Self = Self(0x10);
    /// IPC buffer (type 1).
    pub const IPC_BUFFER1: Self = Self(
        Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::IPC_SEND_ALLOWED_TYPE1.0
            | Self::MAPPED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::MAP_DEVICE_ALIGNED_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::LINEAR_MAPPED.0
            | 0x11,
    );
    /// IPC buffer (type 3).
    pub const IPC_BUFFER3: Self = Self(
        Self::IPC_SEND_ALLOWED_TYPE3.0
            | Self::MAPPED.0
            | Self::QUERY_PHYSICAL_ADDRESS_ALLOWED.0
            | Self::MAP_DEVICE_ALLOWED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::LINEAR_MAPPED.0
            | 0x12,
    );
    /// Kernel stack.
    pub const KERNEL_STACK: Self = Self(Self::MAPPED.0 | 0x13);
    /// Read-only code.
    pub const CODE_READ_ONLY: Self = Self(
        Self::FORCE_READ_WRITABLE_BY_DEBUG_SYSCALLS.0
            | Self::MAPPED.0
            | Self::IS_POOL_ALLOCATED.0
            | Self::LINEAR_MAPPED.0
            | 0x14,
    );
    /// Writable code.
    pub const CODE_WRITABLE: Self =
        Self(Self::MAPPED.0 | Self::IS_POOL_ALLOCATED.0 | Self::LINEAR_MAPPED.0 | 0x15);

    /// The low-byte mask selecting the state index.
    pub const USER_MASK: u32 = 0xFF;

    /// The raw packed value.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Constructs a state from a raw packed value.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns `true` if all of `flags`' bits are set (the C# `(state & f) == f`).
    #[must_use]
    pub const fn contains(self, flags: Self) -> bool {
        (self.0 & flags.0) == flags.0
    }

    /// The state-index byte (low 8 bits), identifying the base state.
    #[must_use]
    pub const fn index(self) -> u8 {
        #[allow(clippy::cast_possible_truncation)]
        let index = (self.0 & Self::USER_MASK) as u8;
        index
    }
}
