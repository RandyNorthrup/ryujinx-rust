// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The multithreaded GAL command stream.
//!
//! Bridges a thread-affine (`!Send`) backend renderer to the `Send + Sync` GAL
//! [`Renderer`](crate::traits::Renderer) trait by running all GPU work on a
//! dedicated render thread. [`RenderThread`] is the engine; per-resource command
//! proxies layer on top. Mirrors C# `Ryujinx.Graphics.GAL.Multithreading`.

pub mod render_thread;
pub mod threaded_pipeline;
pub mod threaded_renderer;
pub mod threaded_resources;

pub use render_thread::RenderThread;
pub use threaded_pipeline::ThreadedPipeline;
pub use threaded_renderer::{ThreadedRenderer, ThreadedWindow};
pub use threaded_resources::{
    ThreadedCounterEvent, ThreadedImageArray, ThreadedProgram, ThreadedSampler, ThreadedTexture,
    ThreadedTextureArray,
};
