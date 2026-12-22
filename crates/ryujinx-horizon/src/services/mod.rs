// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Horizon system services (HLE), built on the [`crate::sf`] IPC framework.
//!
//! Each service is an [`crate::sf::service::IpcService`] dispatching CMIF
//! commands; [`crate::boot::ServiceHost`] registers them with the service
//! manager. The boot-critical settings/time/secure/process/log/account services
//! plus the application/applet (`ns`/`am`) and the wider system catalog live in
//! the submodules here.

pub mod account;
pub mod am;
pub mod am_applet;
pub mod am_controllers;
pub mod am_proxy;
pub mod am_storage;
pub mod amiibo;
pub mod aoc;
pub mod apm;
pub mod audio_in;
pub mod audio_out;
pub mod audio_renderer;
pub mod binder;
pub mod bluetooth;
pub mod bsd;
pub mod buffer_queue;
pub mod catalog;
pub mod display;
pub mod dmnt;
pub mod ectx;
pub mod erpt;
pub mod extra;
pub mod fs_proxy;
pub mod gpu_address_space;
pub mod gpu_backend;
pub mod gsv;
pub mod guest_memory;
pub mod hid;
pub mod host1x;
pub mod hwopus;
pub mod ldn;
pub mod lm;
pub mod mmnv;
pub mod nifm;
pub mod ns;
pub mod nsd;
pub mod nvdrv;
pub mod nvhost_gpu;
pub mod nvhost_syncpt;
pub mod nvmap;
pub mod pctl;
pub mod pl;
pub mod pm;
pub mod save_data;
pub mod set;
pub mod set_sys;
pub mod sfdnsres;
pub mod spl;
pub mod ssl;
pub mod switch2;
pub mod syncpoints;
pub mod time;
pub mod time_zone;

/// Build a Horizon result code from a module id and description
/// (`module | (description << 9)`); `0` is success.
#[must_use]
pub const fn result(module: u32, description: u32) -> u32 {
    (module & 0x1FF) | (description << 9)
}

/// Common result: an unsupported/unimplemented command id.
pub const UNKNOWN_COMMAND: u32 = 0xF601;

/// Common result: a malformed CMIF request.
///
/// The input raw data is too short to hold the command's declared arguments, or
/// a required buffer is absent. C# rejects these in the SF/CMIF layer
/// (`SfResult.InvalidInHeader`, module 10 desc 211) before the handler runs; the
/// HLE handlers guard explicitly.
pub const INVALID_REQUEST: u32 = result(10, 211);
