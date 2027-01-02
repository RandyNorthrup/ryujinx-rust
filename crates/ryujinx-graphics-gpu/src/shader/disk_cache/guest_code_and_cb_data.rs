// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Guest shader code and constant buffer data.

use std::sync::Arc;

/// Guest shader code paired with constant buffer 1 data.
#[derive(Debug, Clone)]
pub struct GuestCodeAndCbData {
    /// Shared guest shader machine code.
    pub code: Arc<[u8]>,
    /// Constant buffer 1 data.
    pub cb1_data: Vec<u8>,
}

impl GuestCodeAndCbData {
    /// Creates a new `GuestCodeAndCbData`.
    #[must_use]
    pub fn new(code: impl Into<Arc<[u8]>>, cb1_data: Vec<u8>) -> Self {
        Self {
            code: code.into(),
            cb1_data,
        }
    }
}
