// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The library-applet framework: identifiers, the common argument header, the
//! applet data pipe, and storage payloads. Port of C#
//! `Ryujinx.HLE.HOS.Applets` (+ the `Am.AppletAE` applet plumbing).
//!
//! Library applets (software keyboard, player select, error, ...) are launched
//! by the system to handle UI tasks. They receive a [`CommonArguments`] header
//! and exchange [`AppletStorage`] payloads with their host over an
//! [`AppletSession`]. The concrete applets and the `AppletManager` that creates
//! them by [`AppletId`] build on these foundations.

pub mod applet;
pub mod applet_id;
pub mod browser;
pub mod cabinet;
pub mod common_arguments;
pub mod context;
pub mod controller;
pub mod dummy;
pub mod error;
pub mod manager;
pub mod player_select;
pub mod session;
pub mod software_keyboard;
pub mod storage;

pub use applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
pub use applet_id::AppletId;
pub use browser::{BrowserApplet, ShimKind};
pub use cabinet::CabinetApplet;
pub use common_arguments::{COMMON_ARGUMENTS_SIZE, CommonArguments};
pub use context::AppletContext;
pub use controller::{ControllerApplet, ControllerSupportOutcome};
pub use dummy::DummyApplet;
pub use error::{ErrorApplet, ErrorInfo};
pub use manager::AppletManager;
pub use player_select::PlayerSelectApplet;
pub use session::AppletSession;
pub use software_keyboard::SoftwareKeyboardApplet;
pub use storage::{AppletStorage, make_launch_params};
