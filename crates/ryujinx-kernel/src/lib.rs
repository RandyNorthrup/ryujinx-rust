// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Horizon microkernel -- the `HOS/Kernel` port.
//!
//! Corresponds to C# `Ryujinx.HLE.HOS.Kernel`: the kernel object model
//! (processes, threads, scheduler), virtual-memory bookkeeping, synchronization
//! primitives, IPC, and the supervisor-call (SVC) layer. This is the boot
//! foundation every HLE service sits on.
//!
//! The build order within the kernel follows the plan's Phase 5 milestones:
//! M5.1 memory bookkeeping first, then processes/threads/scheduler, sync, IPC,
//! and finally the SVC dispatch layer.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

pub mod constants;
pub mod ipc;
pub mod kernel;
pub mod memory;
pub mod process;
pub mod threading;
