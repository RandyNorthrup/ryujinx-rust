// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Error types for memory operations.
//!
//! Corresponds to C# `InvalidMemoryRegionException`,
//! `MemoryNotContiguousException`, `MemoryProtectionException`.

/// Errors that can occur during memory operations.
#[derive(Debug, thiserror::Error)]
pub enum MemoryError {
    /// Attempted to access an unmapped or invalid memory region.
    #[error("invalid memory region at address 0x{address:016X}, size 0x{size:X}")]
    InvalidRegion {
        /// The virtual address of the invalid access.
        address: u64,
        /// The size of the access.
        size: u64,
    },

    /// A memory region is not contiguous in physical memory.
    #[error("memory region at 0x{address:016X} (size 0x{size:X}) is not contiguous")]
    NotContiguous {
        /// The virtual address of the region.
        address: u64,
        /// The size of the region.
        size: u64,
    },

    /// Failed to set memory protection.
    #[error("failed to set memory protection at 0x{address:016X}: {reason}")]
    ProtectionFailed {
        /// The address where protection change failed.
        address: u64,
        /// Human-readable reason for the failure.
        reason: String,
    },

    /// Platform-specific memory operation failed.
    #[error("platform memory operation failed: {0}")]
    Platform(String),

    /// Address is out of range for the address space.
    #[error("address 0x{address:016X} + size 0x{size:X} exceeds address space (0x{limit:X})")]
    OutOfRange {
        /// The address that was out of range.
        address: u64,
        /// The size of the access.
        size: u64,
        /// The address space limit.
        limit: u64,
    },
}

/// Result type alias for memory operations.
pub type MemoryResult<T> = std::result::Result<T, MemoryError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display() {
        let err = MemoryError::InvalidRegion {
            address: 0x1000,
            size: 0x100,
        };
        let msg = err.to_string();
        assert!(msg.contains("0000000000001000"));
        assert!(msg.contains("100"));
    }

    #[test]
    fn error_out_of_range() {
        let err = MemoryError::OutOfRange {
            address: 0xFF00_0000,
            size: 0x1000,
            limit: 0x1_0000_0000,
        };
        assert!(err.to_string().contains("exceeds address space"));
    }

    #[test]
    fn error_not_contiguous() {
        let err = MemoryError::NotContiguous {
            address: 0x2000,
            size: 0x4000,
        };
        let msg = err.to_string();
        assert!(msg.contains("not contiguous"));
        assert!(msg.contains("2000"));
    }

    #[test]
    fn error_protection_failed() {
        let err = MemoryError::ProtectionFailed {
            address: 0xABCD,
            reason: "permission denied".to_string(),
        };
        let msg = err.to_string();
        assert!(msg.contains("protection"));
        assert!(msg.contains("permission denied"));
    }

    #[test]
    fn error_platform() {
        let err = MemoryError::Platform("mmap failed".to_string());
        assert!(err.to_string().contains("mmap failed"));
    }

    #[test]
    fn error_is_std_error() {
        let err: Box<dyn std::error::Error> = Box::new(MemoryError::Platform("test".to_string()));
        assert_ne!(err.to_string(), "");
    }
}
