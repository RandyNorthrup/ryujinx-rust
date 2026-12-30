// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! High-Level Emulation: Switch OS services, applets, and the CPU<->service
//! seam.
//!
//! [`ipc_bridge`] routes a guest `svcSendSyncRequest` (Phase-6 execution) into
//! the Phase-7 IPC service framework (`ryujinx_horizon::sf`).

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

pub mod application;
pub mod audio;
pub mod cheats;
pub mod content;
/// Diagnostic-only per-dispatch-unit Unicorn differential (`cpu-shadow` feature).
#[cfg(feature = "cpu-shadow")]
pub mod cpu_shadow;
pub mod debugger;
pub mod exec;
pub mod firmware;
pub mod fs;
pub mod gpu_executor;
pub mod gpu_memory;
pub mod gpu_syncpoints;
pub mod gsv_video;
pub mod host1x;
pub mod ipc_bridge;
pub mod jit_service;
pub mod loader;
pub mod mods;
pub mod patches;
pub mod storage_timing;
