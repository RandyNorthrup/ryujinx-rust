// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Kernel-wide constants. Mirrors C# `KernelConstants` and related values.

/// Number of supervisor calls (SVCs).
pub const SUPERVISOR_CALL_COUNT: usize = 0xC0;

/// Number of CPU cores (Switch is a quad-core Tegra X1).
pub const CPU_CORES_COUNT: u32 = 4;
