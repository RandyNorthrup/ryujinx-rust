// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ryujinx -- Nintendo Switch emulator written in Rust.
//!
//! This is the main entry point for the Ryujinx emulator application.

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
mod test_harness;
mod updater;
mod window;

fn main() -> anyhow::Result<()> {
    app::run()
}
