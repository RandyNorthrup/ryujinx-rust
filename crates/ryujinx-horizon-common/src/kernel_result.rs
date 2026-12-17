// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Kernel result codes (module 1).
//!
//! These are the standard error codes returned by the Horizon kernel.
//! Each constant is a [`Result`] with module ID 1 and a specific
//! description code.
//!
//! Corresponds to C# `Ryujinx.Horizon.Common.KernelResult`.

use crate::Result;

/// Kernel module ID.
const MODULE_ID: i32 = 1;

/// Session count exceeded.
pub const SESSION_COUNT_EXCEEDED: Result = Result::new(MODULE_ID, 7);
/// Invalid capability descriptor.
pub const INVALID_CAPABILITY: Result = Result::new(MODULE_ID, 14);
/// Thread has not been started.
pub const THREAD_NOT_STARTED: Result = Result::new(MODULE_ID, 57);
/// Thread is terminating.
pub const THREAD_TERMINATING: Result = Result::new(MODULE_ID, 59);
/// Invalid size parameter.
pub const INVALID_SIZE: Result = Result::new(MODULE_ID, 101);
/// Invalid address parameter.
pub const INVALID_ADDRESS: Result = Result::new(MODULE_ID, 102);
/// Out of kernel resources.
pub const OUT_OF_RESOURCE: Result = Result::new(MODULE_ID, 103);
/// Out of memory.
pub const OUT_OF_MEMORY: Result = Result::new(MODULE_ID, 104);
/// Handle table is full.
pub const HANDLE_TABLE_FULL: Result = Result::new(MODULE_ID, 105);
/// Invalid memory state.
pub const INVALID_MEM_STATE: Result = Result::new(MODULE_ID, 106);
/// Invalid memory permission.
pub const INVALID_PERMISSION: Result = Result::new(MODULE_ID, 108);
/// Invalid memory range.
pub const INVALID_MEM_RANGE: Result = Result::new(MODULE_ID, 110);
/// Invalid thread priority.
pub const INVALID_PRIORITY: Result = Result::new(MODULE_ID, 112);
/// Invalid CPU core ID.
pub const INVALID_CPU_CORE: Result = Result::new(MODULE_ID, 113);
/// Invalid handle.
pub const INVALID_HANDLE: Result = Result::new(MODULE_ID, 114);
/// User-space copy failed.
pub const USER_COPY_FAILED: Result = Result::new(MODULE_ID, 115);
/// Invalid parameter combination.
pub const INVALID_COMBINATION: Result = Result::new(MODULE_ID, 116);
/// Operation timed out.
pub const TIMED_OUT: Result = Result::new(MODULE_ID, 117);
/// Operation was cancelled.
pub const CANCELLED: Result = Result::new(MODULE_ID, 118);
/// Maximum exceeded.
pub const MAXIMUM_EXCEEDED: Result = Result::new(MODULE_ID, 119);
/// Invalid enum value.
pub const INVALID_ENUM_VALUE: Result = Result::new(MODULE_ID, 120);
/// Not found.
pub const NOT_FOUND: Result = Result::new(MODULE_ID, 121);
/// Invalid thread.
pub const INVALID_THREAD: Result = Result::new(MODULE_ID, 122);
/// Port remote end closed.
pub const PORT_REMOTE_CLOSED: Result = Result::new(MODULE_ID, 123);
/// Invalid state.
pub const INVALID_STATE: Result = Result::new(MODULE_ID, 125);
/// Reserved value used.
pub const RESERVED_VALUE: Result = Result::new(MODULE_ID, 126);
/// Port closed.
pub const PORT_CLOSED: Result = Result::new(MODULE_ID, 131);
/// Resource limit exceeded.
pub const RES_LIMIT_EXCEEDED: Result = Result::new(MODULE_ID, 132);
/// Receive list broken.
pub const RECEIVE_LIST_BROKEN: Result = Result::new(MODULE_ID, 258);
/// Out of virtual address space.
pub const OUT_OF_VA_SPACE: Result = Result::new(MODULE_ID, 259);
/// Command buffer too small.
pub const CMD_BUFFER_TOO_SMALL: Result = Result::new(MODULE_ID, 260);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_kernel_results_have_module_1() {
        let results = [
            SESSION_COUNT_EXCEEDED,
            INVALID_CAPABILITY,
            THREAD_NOT_STARTED,
            THREAD_TERMINATING,
            INVALID_SIZE,
            INVALID_ADDRESS,
            OUT_OF_RESOURCE,
            OUT_OF_MEMORY,
            HANDLE_TABLE_FULL,
            INVALID_MEM_STATE,
            INVALID_PERMISSION,
            INVALID_MEM_RANGE,
            INVALID_PRIORITY,
            INVALID_CPU_CORE,
            INVALID_HANDLE,
            USER_COPY_FAILED,
            INVALID_COMBINATION,
            TIMED_OUT,
            CANCELLED,
            MAXIMUM_EXCEEDED,
            INVALID_ENUM_VALUE,
            NOT_FOUND,
            INVALID_THREAD,
            PORT_REMOTE_CLOSED,
            INVALID_STATE,
            RESERVED_VALUE,
            PORT_CLOSED,
            RES_LIMIT_EXCEEDED,
            RECEIVE_LIST_BROKEN,
            OUT_OF_VA_SPACE,
            CMD_BUFFER_TOO_SMALL,
        ];

        for r in results {
            assert_eq!(r.module(), 1, "Result {r:?} should have module 1");
            assert!(r.is_failure(), "Kernel results should be failures");
        }
    }

    #[test]
    fn timed_out_encoding() {
        assert_eq!(TIMED_OUT.error_code(), 0xEA01);
        assert_eq!(TIMED_OUT.description(), 117);
    }

    #[test]
    fn thread_terminating_encoding() {
        assert_eq!(THREAD_TERMINATING.description(), 59);
    }

    #[test]
    fn result_count_matches_array() {
        // Verify all 31 kernel result constants are accounted for
        let results = [
            SESSION_COUNT_EXCEEDED,
            INVALID_CAPABILITY,
            THREAD_NOT_STARTED,
            THREAD_TERMINATING,
            INVALID_SIZE,
            INVALID_ADDRESS,
            OUT_OF_RESOURCE,
            OUT_OF_MEMORY,
            HANDLE_TABLE_FULL,
            INVALID_MEM_STATE,
            INVALID_PERMISSION,
            INVALID_MEM_RANGE,
            INVALID_PRIORITY,
            INVALID_CPU_CORE,
            INVALID_HANDLE,
            USER_COPY_FAILED,
            INVALID_COMBINATION,
            TIMED_OUT,
            CANCELLED,
            MAXIMUM_EXCEEDED,
            INVALID_ENUM_VALUE,
            NOT_FOUND,
            INVALID_THREAD,
            PORT_REMOTE_CLOSED,
            INVALID_STATE,
            RESERVED_VALUE,
            PORT_CLOSED,
            RES_LIMIT_EXCEEDED,
            RECEIVE_LIST_BROKEN,
            OUT_OF_VA_SPACE,
            CMD_BUFFER_TOO_SMALL,
        ];
        assert_eq!(results.len(), 31);
    }

    #[test]
    fn all_descriptions_unique() {
        let results = [
            SESSION_COUNT_EXCEEDED,
            INVALID_CAPABILITY,
            THREAD_NOT_STARTED,
            THREAD_TERMINATING,
            INVALID_SIZE,
            INVALID_ADDRESS,
            OUT_OF_RESOURCE,
            OUT_OF_MEMORY,
            HANDLE_TABLE_FULL,
            INVALID_MEM_STATE,
            INVALID_PERMISSION,
            INVALID_MEM_RANGE,
            INVALID_PRIORITY,
            INVALID_CPU_CORE,
            INVALID_HANDLE,
            USER_COPY_FAILED,
            INVALID_COMBINATION,
            TIMED_OUT,
            CANCELLED,
            MAXIMUM_EXCEEDED,
            INVALID_ENUM_VALUE,
            NOT_FOUND,
            INVALID_THREAD,
            PORT_REMOTE_CLOSED,
            INVALID_STATE,
            RESERVED_VALUE,
            PORT_CLOSED,
            RES_LIMIT_EXCEEDED,
            RECEIVE_LIST_BROKEN,
            OUT_OF_VA_SPACE,
            CMD_BUFFER_TOO_SMALL,
        ];
        let mut descriptions: Vec<i32> = results.iter().map(|r| r.description()).collect();
        descriptions.sort_unstable();
        descriptions.dedup();
        assert_eq!(
            descriptions.len(),
            results.len(),
            "duplicate descriptions found"
        );
    }

    #[test]
    fn specific_descriptions() {
        assert_eq!(SESSION_COUNT_EXCEEDED.description(), 7);
        assert_eq!(INVALID_CAPABILITY.description(), 14);
        assert_eq!(CMD_BUFFER_TOO_SMALL.description(), 260);
        assert_eq!(CANCELLED.description(), 118);
        assert_eq!(OUT_OF_VA_SPACE.description(), 259);
    }

    #[test]
    fn kernel_results_have_known_names() {
        // A few kernel results should have names in the lookup table
        let named = [
            TIMED_OUT,
            CANCELLED,
            INVALID_SIZE,
            OUT_OF_MEMORY,
            INVALID_HANDLE,
        ];
        for r in named {
            let display = format!("{r}");
            // Should display a name, not the printable code
            assert!(
                !display.contains('-'),
                "Expected a name for {r:?}, got: {display}"
            );
        }
    }
}
