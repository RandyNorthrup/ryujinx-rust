// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host input backends: real [`GamepadDriver`](crate::driver::GamepadDriver)
//! implementations over platform controller libraries.
//!
//! [`gilrs`] (behind `backend-gilrs`) is the default cross-platform backend;
//! `sdl3` (behind `backend-sdl3`) is the SDL3 alternative. Both follow the
//! owner-thread pattern: the library's context lives on a dedicated polling
//! thread (it may not be `Send`), and only cached, `Send` state snapshots are
//! shared with the consumer.

#[cfg(feature = "backend-gilrs")]
pub mod gilrs;

#[cfg(feature = "backend-sdl3")]
pub mod sdl3;
