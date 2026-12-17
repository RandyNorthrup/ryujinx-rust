// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Graphics debug verbosity.

use serde::{Deserialize, Serialize};

/// Level of graphics API debug output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum GraphicsDebugLevel {
    /// No debug output.
    #[default]
    None,
    /// Only errors.
    Error,
    /// Errors and performance warnings.
    Slowdowns,
    /// Full validation output.
    All,
}
