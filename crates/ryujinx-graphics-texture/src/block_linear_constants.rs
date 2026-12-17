// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

/// Width of a GOB (Graphics Operation Block) in bytes.
pub const GOB_STRIDE: i32 = 64;

/// Height of a GOB in rows.
pub const GOB_HEIGHT: i32 = 8;

/// Size of a GOB in bytes (`GOB_STRIDE * GOB_HEIGHT`).
pub const GOB_SIZE: i32 = GOB_STRIDE * GOB_HEIGHT; // 512
