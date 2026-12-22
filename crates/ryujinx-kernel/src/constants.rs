// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Kernel-wide constants. Mirrors C# `KernelConstants` and related values.

/// Number of supervisor calls (SVCs).
pub const SUPERVISOR_CALL_COUNT: usize = 0xC0;

/// Number of CPU cores on Switch 1 (quad-core Tegra X1).
pub const CPU_CORES_COUNT: u32 = 4;

/// Maximum virtual CPU cores supported across Switch 1 (4) and Switch 2 (`Ounce`, 6..=8).
pub const MAX_CPU_CORES_COUNT: usize = 8;
