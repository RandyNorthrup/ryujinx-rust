// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `SwitchEmu` — Open-Source Nintendo Switch & Switch 2 emulator written in Rust.
//!
//! Main entry point for the `SwitchEmu` desktop GUI and CLI application.

#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]
#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
// clippy::cargo is checked at workspace level
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

mod app;
mod big_picture;
mod cli;
mod compat_report;
mod config;
mod crash_report;
mod discord;
mod emulator;
mod gui;
mod locale;
mod save_manager;
mod shader_precompile;
mod test_harness;
mod updater;
mod window;

fn main() -> anyhow::Result<()> {
    app::run()
}
