// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Stack unwinding metadata for compiled functions.
//!
//! These types describe the prolog of a compiled function so that the
//! runtime can unwind the stack for exception handling or debugging.

// ---------------------------------------------------------------------------
// UnwindPseudoOp
// ---------------------------------------------------------------------------

/// Pseudo-operations that describe prolog actions for stack unwinding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum UnwindPseudoOp {
    /// A register was pushed onto the stack.
    PushReg = 0,
    /// A frame pointer was established.
    SetFrame = 1,
    /// Stack space was allocated.
    AllocStack = 2,
    /// A general-purpose register was saved to the stack.
    SaveReg = 3,
    /// An XMM/SIMD register was saved to the stack.
    SaveXmm128 = 4,
}

// ---------------------------------------------------------------------------
// UnwindPushEntry
// ---------------------------------------------------------------------------

/// Serialized stride of an [`UnwindPushEntry`] (bytes) for binary format compat.
pub const UNWIND_PUSH_ENTRY_STRIDE: usize = 16;

/// A single prolog action entry for stack unwinding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnwindPushEntry {
    /// The pseudo-operation that was performed.
    pub pseudo_op: UnwindPseudoOp,
    /// Byte offset from the start of the function to where this action occurs.
    pub prolog_offset: i32,
    /// Register index (or -1 if not applicable).
    pub reg_index: i32,
    /// Stack offset or allocation size (or -1 if not applicable).
    pub stack_offset_or_alloc_size: i32,
}

impl UnwindPushEntry {
    /// Create a new unwind push entry.
    #[must_use]
    pub const fn new(
        pseudo_op: UnwindPseudoOp,
        prolog_offset: i32,
        reg_index: i32,
        stack_offset_or_alloc_size: i32,
    ) -> Self {
        Self {
            pseudo_op,
            prolog_offset,
            reg_index,
            stack_offset_or_alloc_size,
        }
    }
}

// ---------------------------------------------------------------------------
// UnwindInfo
// ---------------------------------------------------------------------------

/// Serialized stride of an [`UnwindInfo`] header (bytes) for binary format compat.
pub const UNWIND_INFO_STRIDE: usize = 4;

/// Stack unwinding information for a compiled function.
///
/// Contains the set of prolog actions and the total prolog byte size.
#[derive(Debug, Clone, Default)]
pub struct UnwindInfo {
    /// Ordered list of prolog actions.
    pub push_entries: Vec<UnwindPushEntry>,
    /// Total size of the prolog in bytes.
    pub prolog_size: i32,
}

impl UnwindInfo {
    /// Create a new unwind info.
    #[must_use]
    pub const fn new(push_entries: Vec<UnwindPushEntry>, prolog_size: i32) -> Self {
        Self {
            push_entries,
            prolog_size,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwind_push_entry_fields() {
        let entry = UnwindPushEntry::new(UnwindPseudoOp::PushReg, 4, 7, -1);
        assert_eq!(entry.pseudo_op, UnwindPseudoOp::PushReg);
        assert_eq!(entry.prolog_offset, 4);
        assert_eq!(entry.reg_index, 7);
        assert_eq!(entry.stack_offset_or_alloc_size, -1);
    }

    #[test]
    fn unwind_info_default_empty() {
        let info = UnwindInfo::default();
        assert_eq!(info.push_entries, []);
        assert_eq!(info.prolog_size, 0);
    }

    #[test]
    fn unwind_info_with_entries() {
        let entries = vec![
            UnwindPushEntry::new(UnwindPseudoOp::PushReg, 1, 6, -1),
            UnwindPushEntry::new(UnwindPseudoOp::AllocStack, 5, -1, 0x20),
        ];
        let info = UnwindInfo::new(entries, 5);
        assert_eq!(info.push_entries.len(), 2);
        assert_eq!(info.prolog_size, 5);
    }
}
