// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Process object model (M5.3): the handle table, process capabilities, and
//! `KProcess` itself. Corresponds to C# `Ryujinx.HLE.HOS.Kernel.Process`.

pub mod capabilities;
pub mod creation_info;
pub mod handle_table;
#[allow(clippy::module_inception)]
pub mod process;
pub mod state;
pub mod tls;

pub use capabilities::{KProcessCapabilities, MemoryMapRequest};
pub use creation_info::ProcessCreationInfo;
pub use handle_table::{KHandleTable, SELF_PROCESS_HANDLE, SELF_THREAD_HANDLE};
pub use process::{KObjectId, KProcess};
pub use state::ProcessState;
pub use tls::KTlsPageManager;
