// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Horizon OS high-level-emulation services and the IPC service framework.
//!
//! This crate hosts the HLE side of Horizon: the [`sf`] service framework
//! (HIPC/CMIF marshalling + `IpcService` dispatch) and the system services
//! built on it (starting with the service manager, `sm`).

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

pub mod applets;
pub mod boot;
pub mod services;
pub mod sf;
