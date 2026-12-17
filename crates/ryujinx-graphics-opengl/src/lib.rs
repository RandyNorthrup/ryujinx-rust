// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The OpenGL backend for the GAL (graphics abstraction layer).
//!
//! Built on `gl` + `glutin` (a headless surfaceless EGL context, so it runs
//! without a window system). [`GlContext`] brings up the context and the
//! off-screen FBO primitives; the GAL `Renderer` and resource/pipeline
//! machinery are layered on top, mirroring the structure of the Vulkan backend.
//!
//! This crate contains `unsafe` FFI to the OpenGL API; every `unsafe` block
//! carries a SAFETY comment explaining the invariants it relies on.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
// Note: unsafe_code is allowed in this crate for FFI / low-level ops.

pub mod buffer;
pub mod context;
pub mod pipeline;
pub mod program;
pub mod queries;
pub mod renderer;
pub mod resources;
pub mod sampler;
pub mod texture;

pub use buffer::{GlBuffer, GlBufferRegistry};
pub use context::{GlContext, OpenGlError};
pub use pipeline::GlPipeline;
pub use program::GlProgram;
pub use queries::{BufferedQuery, Counters, GlCounterEvent};
pub use renderer::GlRenderer;
pub use resources::{GlImageArray, GlTextureArray, GlWindow};
pub use sampler::GlSampler;
pub use texture::GlTexture;
