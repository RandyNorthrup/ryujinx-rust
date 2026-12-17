// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Default variable name prefixes for GLSL output.

/// Prefix for local temporary variables (e.g. `temp_0`).
pub const LOCAL_NAME_PREFIX: &str = "temp";

/// Prefix for per-patch attributes (e.g. `patch_attr_0`).
pub const PER_PATCH_ATTRIBUTE_PREFIX: &str = "patch_attr_";

/// Prefix for input attributes (e.g. `in_attr0`).
pub const I_ATTRIBUTE_PREFIX: &str = "in_attr";

/// Prefix for output attributes (e.g. `out_attr0`).
pub const O_ATTRIBUTE_PREFIX: &str = "out_attr";

/// Prefix for function arguments (e.g. `a0`).
pub const ARGUMENT_NAME_PREFIX: &str = "a";

/// Name for undefined values.
pub const UNDEFINED_NAME: &str = "undef";
