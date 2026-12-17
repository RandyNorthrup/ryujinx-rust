// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Guest shader code and constant buffer data.

/// Guest shader code paired with constant buffer 1 data.
#[derive(Debug, Clone)]
pub struct GuestCodeAndCbData {
    /// Guest shader machine code.
    pub code: Vec<u8>,
    /// Constant buffer 1 data.
    pub cb1_data: Vec<u8>,
}

impl GuestCodeAndCbData {
    /// Creates a new `GuestCodeAndCbData`.
    #[must_use]
    pub const fn new(code: Vec<u8>, cb1_data: Vec<u8>) -> Self {
        Self { code, cb1_data }
    }
}
