// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Service framework (`sf`): the HIPC/CMIF marshalling and IPC dispatch layer.
//!
//! Mirrors the C# `Ryujinx.Horizon.Sf`/`Common` namespaces. [`hipc`] decodes
//! and encodes the on-wire HIPC packet (header, handles, buffer descriptors,
//! raw data); [`cmif`] handles the CMIF request/response headers carried in the
//! raw data; [`service`] is the [`IpcService`](service::IpcService) trait and
//! the command-dispatch glue.

pub mod cmif;
pub mod event;
pub mod hipc;
pub mod memory;
pub mod server;
pub mod service;
